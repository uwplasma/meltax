"""Figures and movie of a run, drawn from the files in its result folder.

:func:`draw` reads ``summary.json``, ``fields.npz``, ``maps.npz`` and, for the movie, ``frames.npz``. :class:`Frames`
collects the planes that go into ``frames.npz`` while a run is under way; it only reads the state. Matplotlib is
imported when something is drawn, not with meltax.
"""
import json
import shutil
import subprocess
from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

NIGHT, INK, SOFT, FRONT, COPPER = "#0d0a14", "#f4f1fa", "#aba3ba", "#fff0e0", "#7a4426"
SERIES = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b")  # categorical, checked on NIGHT
ARGON = ("#0d0a14", "#170c33", "#2c1469", "#4b27b8", "#6846ec", "#8067ff", "#a6a2ff", "#cfe0ff", "#ffffff")
LIQUID = ("#4a0f0c", "#7c1a0c", "#ad2c0b", "#d8470f", "#f26f1d", "#ff9f3a", "#ffd08a", "#fff4da")
SOLID = ("#20222e", "#3a3f52", "#5a6178", "#868da3")
STYLE = {"figure.facecolor": NIGHT, "axes.facecolor": NIGHT, "savefig.facecolor": NIGHT, "text.color": INK,
         "axes.labelcolor": SOFT, "axes.edgecolor": "#4a4458", "xtick.color": SOFT, "ytick.color": SOFT, "font.size": 12,
         "axes.titlesize": 13, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
         "grid.color": "#2a2536", "lines.linewidth": 2.0, "legend.frameon": False}


# ------------------------------------------------------------------------------------------------ snapshots of a run
class Frames:
    """Planes of the state at up to ``limit`` instants. Call it after every chunk with a function that returns them:
    when the list is full every second entry is dropped and only every second call is kept from then on, so a run of
    any length ends with between limit/2 and limit evenly spaced instants."""

    def __init__(self, limit=120):
        self.items, self.limit, self.stride, self.calls, self.last = [], limit, 1, 0, None

    def __call__(self, planes):
        self.calls, self.last = self.calls + 1, planes
        if self.calls % self.stride == 0:
            self._keep()
            if len(self.items) > self.limit:
                self.items, self.stride = self.items[1::2], 2 * self.stride

    def _keep(self):
        self.items.append({k: np.asarray(v, np.float32) for k, v in self.last().items()})
        self.last = None

    def save(self, out):
        """Write out/frames.npz, ending with the last instant offered."""
        if self.last:
            self._keep()
        if len(self.items) > 1:
            np.savez_compressed(Path(out) / "frames.npz", **{k: np.stack([m[k] for m in self.items]) for k in self.items[0]})


@partial(jax.jit, static_argnums=0)
def pool_frame(pool, s):
    """Section y = 0 (mean of the two middle rows) and top cells of a pool state."""
    T, f = pool.thermo(s["h"], s["c"])
    j = T.shape[1] // 2
    mid = lambda a: 0.5 * (a[..., j - 1, :] + a[..., j, :])
    return dict(t=s["t"], T=mid(T), f=mid(f), U=mid(s["U"][np.array([0, 2])]), T_top=T[..., -1], f_top=f[..., -1], U_top=s["U"][:2, ..., -1])


def diagonal(tips, shape):
    """Whether the plane to show is x = y: the first electrode sits on a diagonal and the grid has one."""
    x, y = abs(tips[0][0]), abs(tips[0][1])
    return bool(x > 1e-6 and abs(x - y) < 1e-6 and shape[0] == shape[1])


def arc_frame(cfg, s, t):
    """Temperature and in-plane velocity on the electrode plane, and the temperature of the first cells above the anode."""
    if diagonal(cfg.tips, cfg.shape):
        i = jnp.arange(cfg.shape[0])
        u = s.u[:, i, i, :]
        T, U = s.T[i, i, :], jnp.stack([(u[0] + u[1]) / 2**0.5, u[2]])
    else:
        j = cfg.shape[1] // 2
        T, U = s.T[:, j, :], s.u[np.array([0, 2]), :, j, :]
    return dict(t=t, T=T, U=U, T_top=s.T[:, :, 0])


# ------------------------------------------------------------------------------------------------ colours and resampling
@lru_cache(maxsize=None)
def _ramp(stops):
    """Colormap through `stops` with equal steps of the value looking equally large (arc length in OKLab)."""
    from matplotlib.colors import ListedColormap, to_rgb

    c = np.array([to_rgb(s) for s in stops])
    fine = np.stack([np.interp(np.linspace(0, len(c) - 1, 512), np.arange(len(c)), c[:, i]) for i in range(3)], 1)
    lin = np.where(fine <= 0.04045, fine / 12.92, ((fine + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(lin @ [[0.4122, 0.2119, 0.0883], [0.5363, 0.6807, 0.2817], [0.0514, 0.1074, 0.6300]])
    lab = lms @ [[0.2105, 1.9780, 0.0259], [0.7936, -2.4286, 0.7828], [-0.0041, 0.4506, -0.8087]]
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lab, axis=0), axis=1))])
    return ListedColormap(np.stack([np.interp(np.linspace(0, s[-1], 256), s, fine[:, i]) for i in range(3)], 1))


def _weights(c, p):
    """Matrix of cubic (Catmull-Rom) weights taking values at the cell centres c to the positions p."""
    i = np.interp(p, c, np.arange(len(c)))
    k = np.clip(np.floor(i).astype(int), 0, len(c) - 2)
    t = i - k
    W = np.zeros((len(p), len(c)), np.float32)
    for o, w in zip((-1, 0, 1, 2), ((-t**3 + 2 * t**2 - t), (3 * t**3 - 5 * t**2 + 2), (-3 * t**3 + 4 * t**2 + t), (t**3 - t**2))):
        np.add.at(W, (np.arange(len(p)), np.clip(k + o, 0, len(c) - 1)), 0.5 * w)
    return W


class Raster:
    """Fields given at the centres (a, b) of a grid resampled on na x nb pixels of the box ``lim`` = (a0, a1, b0, b1);
    cells outside ``ok`` take the value of the nearest cell inside. Images are [row from the top, column]."""

    def __init__(self, a, b, na, nb, lim, ok=None):
        from scipy.ndimage import distance_transform_edt

        self.a, self.b, self.lim = np.asarray(a, float), np.asarray(b, float), lim
        self.pa = lim[0] + (np.arange(na) + 0.5) * (lim[1] - lim[0]) / na
        self.pb = lim[3] - (np.arange(nb) + 0.5) * (lim[3] - lim[2]) / nb
        self.wa, self.wb = _weights(self.a, self.pa), _weights(self.b, self.pb)
        self.near = None if ok is None else tuple(distance_transform_edt(~ok, return_distances=False, return_indices=True))

    def __call__(self, F, smooth=0.0):
        from scipy.ndimage import gaussian_filter

        F = np.asarray(F, np.float32) if self.near is None else np.asarray(F, np.float32)[self.near]
        F = gaussian_filter(F, smooth) if smooth else F
        return np.clip((self.wa @ F @ self.wb.T).T, F.min(), F.max())


def _colour(cmap, q, lo, hi):
    lut = cmap(np.arange(256), bytes=True)[:, :3].astype(np.float32)
    return lut[np.clip((q - lo) * (255 / max(hi - lo, 1e-30)), 0, 255).astype(np.uint8)]


def _line(q, level, gy, gx, width=1.6):
    """Anti-aliased cover (0 to 1) of the line q = level, given the image gradient of q."""
    g = np.hypot(gx, gy)
    return np.clip(width - np.abs(q - level) / np.maximum(g, 1e-6), 0, 1)[..., None] * (g > 1e-3)[..., None]


def melt_image(T, f, T_range):
    """RGB (float, 0 to 255) of a temperature image with the solid in slate, the liquid in the metal ramp and the melt
    front (liquid fraction one half) as a line."""
    gy, gx = np.gradient(f)
    liquid = np.clip((f - 0.5) / np.maximum(np.hypot(gx, gy), 1e-6) + 0.5, 0, 1)[..., None]
    line = _line(f, 0.5, gy, gx)
    rgb = _colour(_ramp(SOLID), T, 300.0, T_range[0]) * (1 - liquid) + _colour(_ramp(LIQUID), T, *T_range) * liquid
    return rgb + (np.array([255, 240, 224], np.float32) - rgb) * line


def gas_image(T, T_range=(300.0, 2e4)):
    """RGB of a gas temperature image with isotherms every 2500 K above 5000 K."""
    rgb = _colour(_ramp(ARGON), T, *T_range)
    gy, gx = np.gradient(T)
    level = np.clip(np.round(T / 2500.0) * 2500.0, 5000.0, T_range[1])  # the nearest isotherm of each pixel
    rgb += (np.array([235, 230, 255], np.float32) - rgb) * 0.2 * _line(T, level, gy, gx)
    return rgb


class Tracers:
    """Short streaks carried by the velocity on a Raster; they are reseeded when old or out of the fluid."""

    def __init__(self, r, speed, n, life=36, tail=10, seed=1):
        """`speed`: a high velocity (lengths of the grid per second) that moves a tracer about 5 pixels per frame."""
        self.r, self.life, self.tail, self.rng = r, life, tail, np.random.default_rng(seed)
        self.px = (r.lim[1] - r.lim[0]) / len(r.pa)
        self.dt = 5 * self.px / max(speed, 1e-30)
        self.p = self.seed(n)
        self.age = self.rng.integers(0, life, n)
        self.path = np.repeat(self.p[None], tail, 0)

    def seed(self, n):
        lo, hi = self.r.lim[::2], self.r.lim[1::2]
        return self.rng.uniform(lo, hi, (n, 2))

    def step(self, U, live):
        """U: (2, len(a), len(b)) velocity; live: the same grid, true in the fluid."""
        from scipy.ndimage import map_coordinates

        def at(F, p):
            i = [np.interp(p[:, 0], self.r.a, np.arange(len(self.r.a))), np.interp(p[:, 1], self.r.b, np.arange(len(self.r.b)))]
            return map_coordinates(F, i, order=1, mode="nearest")
        vel = lambda p: np.stack([at(U[0], p), at(U[1], p)], 1)
        self.p = self.p + self.dt * vel(self.p + 0.5 * self.dt * vel(self.p))
        self.age += 1
        new = (self.age >= self.life) | (at(live.astype(np.float32), self.p) < 0.6)
        self.p[new] = self.seed(new.sum())
        self.age[new] = np.where(at(live.astype(np.float32), self.p[new]) < 0.6, self.life, 0)
        self.path = np.concatenate([self.p[None], self.path[:-1]])
        self.path[:, new] = self.p[new]

    def draw(self, img, mask, strength=0.85):
        h, w = img.shape[:2]
        acc = np.zeros((h, w), np.float32)
        env = np.sin(np.pi * np.clip((self.age + 0.5) / self.life, 0, 1)) ** 0.7
        q = np.linspace(0, 1, 6, endpoint=False)[:, None, None, None]
        p = ((1 - q) * self.path[:-1] + q * self.path[1:]).reshape(-1, len(self.p), 2)  # points along the streaks
        age = (q[:, 0, 0, 0][:, None] + np.arange(self.tail - 1)).reshape(-1) / (self.tail - 1)  # 0 at the head
        a = (env[None] * ((1 - age) ** 1.3)[:, None]).astype(np.float32)
        x = (p[..., 0] - self.r.lim[0]) / self.px - 0.5
        y = (self.r.lim[3] - p[..., 1]) / (self.r.lim[3] - self.r.lim[2]) * h - 0.5
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        fx, fy = x - x0, y - y0
        for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            ok = (x0 + dx >= 0) & (x0 + dx < w) & (y0 + dy >= 0) & (y0 + dy < h)
            np.maximum.at(acc.reshape(-1), (y0[ok] + dy) * w + x0[ok] + dx, a[ok] * np.sqrt(wt[ok]).astype(np.float32))
        img += (255 - img) * (strength * acc * mask)[..., None]


# ------------------------------------------------------------------------------------------------ reading a result folder
def read(out):
    """The kind of run ("arc", "pool" or "coupled") and the contents of its result folder."""
    out = Path(out)
    s = json.loads((out / "summary.json").read_text())
    load = lambda name: dict(np.load(out / f"{name}.npz")) if (out / f"{name}.npz").exists() else {}
    kind = "arc" if "scalars" in s else "pool" if "final" in s else "coupled"
    return kind, s, load("fields"), load("maps"), load("frames")


def _pool_view(s, d):
    """Coordinates (mm) and masks of a pool result."""
    x, z = 1e3 * d["x"], 1e3 * d["z"]
    y = 1e3 * d["y"] if "y" in d else x
    R, H = 1e3 * s["R"], 1e3 * s["H"]
    metal = d["metal"] > 0.5 if "metal" in d else np.hypot(*np.meshgrid(x, y, indexing="ij")) <= R
    j = len(y) // 2
    row = metal[:, j - 1] | metal[:, j]
    half = x[row].max() + 0.5 * (x[1] - x[0])  # the wall of the section (the staircase of the cells)
    round_top = not metal.all() and len(y) >= 8
    return dict(x=x, y=y, z=z, R=R, H=H, metal=metal, row=row, half=half, z0=0.0, r=R if round_top else half, top=len(y) >= 8, round=round_top)


def _zoom(v, f, f_top):
    """Narrow the view `v` to the melt when it is small against the metal: f[..., x, z] and f_top[..., x, y] are the
    liquid fractions of the section and the top over the run."""
    liquid = (np.asarray(f) > 0.5).reshape(-1, len(v["x"]), len(v["z"])).any(0) & v["row"][:, None]
    top = (np.asarray(f_top) > 0.5).reshape(-1, len(v["x"]), len(v["y"])).any(0) & v["metal"]
    if not liquid.any():
        return v
    reach = np.hypot(*np.meshgrid(v["x"], v["y"], indexing="ij"))[top].max() if top.any() else np.abs(v["x"])[liquid.any(1)].max()
    half = 1.7 * (reach + v["x"][1] - v["x"][0])
    if half > 0.7 * v["half"]:
        return v
    depth = v["H"] - v["z"][liquid.any(0)].min()
    return dict(v, half=half, r=half, z0=max(0.0, v["H"] - float(np.clip(2.2 * depth, 2 * half / 3, 2 * half / 1.6))))


def _disc(v, top):
    """Cover (0 to 1) of the round button on the pixels of the top view."""
    if not v["round"]:
        return np.ones((len(top.pb), len(top.pa)), np.float32)
    px = (top.lim[1] - top.lim[0]) / len(top.pa)
    return np.clip((v["R"] - np.hypot(*np.meshgrid(top.pa, top.pb))) / px + 0.5, 0, 1).astype(np.float32)


def _section(v, width, height=None):
    """Rasters of the section (`width` x `height` pixels, by default with square pixels) and of the top surface."""
    h = height or max(int(round(width * (v["H"] - v["z0"]) / (2 * v["half"]))), 24)
    sec = Raster(v["x"], v["z"], width, h, (-v["half"], v["half"], v["z0"], v["H"]), np.repeat(v["row"][:, None], len(v["z"]), 1))
    if not v["top"]:
        return sec, None, None
    top = Raster(v["x"], v["y"], h, h, (-v["r"], v["r"], -v["r"], v["r"]), v["metal"])
    disc = _disc(v, top)
    return sec, top, disc


def _T_range(s, T, f):
    """Limits of the metal ramp: the melting range of the case and a high liquid temperature of the run."""
    liquid = T[f > 0.5]
    lo = float(T[(f > 0.05) & (f < 0.95)].mean()) if ((f > 0.05) & (f < 0.95)).any() else float(liquid.min()) if liquid.size else float(T.max())
    return lo, max(float(np.percentile(liquid, 99.5)) if liquid.size else lo, lo + 100.0)


def melt_size(v, f):
    """Depth and width (mm) of the liquid in the section y = 0 of liquid fraction f[..., x, z], read where the fraction,
    linear between cell centres, crosses one half."""
    x, z = np.asarray(v["x"]), np.asarray(v["z"])
    zz = np.linspace(0.0, v["H"], 1001)
    xx = np.linspace(x[0] - 0.5 * (x[1] - x[0]), x[-1] + 0.5 * (x[1] - x[0]), 1001)
    depth, width = [], []
    for g in np.where(v["row"][:, None], np.asarray(f), 0.0).reshape(-1, len(x), len(z)):
        deep = np.interp(zz, z, g.max(0)) > 0.5
        depth.append(v["H"] - zz[np.argmax(deep)] if deep.any() else 0.0)
        width.append((np.interp(xx[:-1] + 0.5 * (xx[1] - xx[0]), x, g[:, -1]) > 0.5).sum() * (xx[1] - xx[0]))
    return np.array(depth), np.array(width)


def _series(history, key, scale=1.0):
    return np.array([h.get(key, np.nan) for h in history], float) * scale


# ------------------------------------------------------------------------------------------------ figures
def _figure(w, h, **kw):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(w, h), dpi=kw.pop("dpi", 150), **kw)
    FigureCanvasAgg(fig)
    return fig


def _bar(fig, ax, cmap, lo, hi, label, norm=None):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    cax = ax.inset_axes([1.02, 0.0, 0.035, 1.0])
    fig.colorbar(ScalarMappable(norm or Normalize(lo, hi), cmap), cax=cax, label=label)
    cax.tick_params(labelsize=10)


def _lines(ax, t, curves, title, ylabel, xlabel, log=False):
    for k, (name, y) in enumerate(curves):
        ax.plot(t, y, color=SERIES[k], label=name, marker="o" if len(t) < 12 else None, ms=5)
    ax.set(title=title, ylabel=ylabel, xlabel=xlabel, yscale="log" if log and any((np.asarray(y) > 0).any() for _, y in curves) else "linear")
    ax.grid(True, lw=0.6)
    if len(curves) > 1:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * (hi / lo) ** 0.3 if log else hi + 0.4 * (hi - lo))  # room for the legend above the curves
        ax.legend(fontsize=10, ncols=2, loc="upper left")


def _melt_axes(fig, ax, rgb, r, T_range, U, live, title, xlabel, ylabel):
    """A temperature image with the melt front, flow arrows and a key."""
    ax.imshow(rgb.astype(np.uint8), extent=r.lim, interpolation="bilinear")
    shown = [np.nonzero((c >= lo) & (c <= hi))[0] for c, lo, hi in ((r.a, *r.lim[:2]), (r.b, *r.lim[2:]))]
    pick = [i[max(1, len(i) // k) // 2:: max(1, len(i) // k)] for i, k in zip(shown, (20, 10))]
    u = np.where(live, U, np.nan)[:, pick[0]][:, :, pick[1]]
    speed = np.hypot(*u)
    if np.isfinite(speed).any() and np.nanmax(speed) > 0:
        ref = float(np.nanpercentile(speed, 95))
        q = ax.quiver(r.a[pick[0]], r.b[pick[1]], u[0].T, u[1].T, color="w", scale=ref * 14, units="inches", scale_units="width", width=0.016, edgecolor="#201018", linewidth=0.3)
        ax.quiverkey(q, 0.72, 1.04, ref, f"{1e3 * ref:.3g} mm/s", labelpos="E", coordinates="axes", fontproperties=dict(size=10))
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)


def pool_figures(out, s, d):
    v = _pool_view(s, d)
    j = len(v["y"]) // 2
    mid = lambda a: 0.5 * (a[..., j - 1, :] + a[..., j, :])
    T, f, U = d["T"], d["f"], d["U"]
    rng = _T_range(s, T[v["metal"]], f[v["metal"]])
    v = _zoom(v, mid(f), f[..., -1])
    sec, top, disc = _section(v, 900)
    aspect = (v["H"] - v["z0"]) / (2 * v["half"])
    fig = _figure(11.5 if v["top"] else 8.0, min(max(5.6 * aspect, 2.6), 7.0) + 1.2, layout="constrained")
    ax = fig.subplots(1, 2 if v["top"] else 1, squeeze=False, width_ratios=[1.0, min(max(aspect, 0.4), 1.0)] if v["top"] else None)[0]
    img = melt_image(sec(mid(T)), sec(mid(f), 0.8), rng)
    _melt_axes(fig, ax[0], img, sec, rng, mid(U[np.array([0, 2])]), mid(f) > 0.5, "section y = 0", "x (mm)", "height above hearth (mm)")
    _bar(fig, ax[0], _ramp(LIQUID), *rng, "liquid (K)")
    if v["top"]:
        rgb = melt_image(top(T[..., -1]), top(f[..., -1], 0.8), rng)
        rgb = rgb * disc[..., None] + np.array([13, 10, 20]) * (1 - disc[..., None])
        _melt_axes(fig, ax[1], rgb, top, rng, U[:2, ..., -1], (f[..., -1] > 0.5) & v["metal"], "top surface", "x (mm)", "y (mm)")
        if (f[..., -1] < 0.5)[v["metal"]].any():
            _bar(fig, ax[1], _ramp(SOLID), 300.0, rng[0], "solid (K)")
    fig.suptitle(f"temperature, melt front (white) and flow at t = {s['history'][-1]['t']:.3g} s", x=0.01, ha="left")
    fig.savefig(out / "section.png")


def pool_history(out, s, d, frames):
    v, h = _pool_view(s, d), s["history"]
    t = _series(h, "t")
    mixing = s.get("mixing")
    fig = _figure(11, 9 if mixing else 6.4, layout="constrained")
    ax = fig.subplots(3 if mixing else 2, 2)
    _lines(ax[0, 0], t, [("melt", _series(h, "melt_fraction", 100))], "melted fraction of the metal", "%", "t (s)")
    _lines(ax[0, 1], t, [("hottest cell", _series(h, "T_max")), ("surface, hottest", _series(h, "T_surf_max")), ("surface, mean", _series(h, "T_surf_mean"))],
           "temperature", "K", "t (s)")
    p = {k: _series(h, k, 1e-3) for k in ("P_arc", "P_hearth", "P_side", "P_rad")}
    _lines(ax[1, 0], t, [("arc, into the top", p["P_arc"]), ("hearth", p["P_hearth"]), ("top: radiation, evaporation", p["P_rad"]), ("side radiation", p["P_side"]),
                         ("stored", p["P_arc"] - p["P_hearth"] - p["P_rad"] - p["P_side"])], "power balance", "kW", "t (s)")
    if frames:
        tf, f = frames["t"], frames["f"]
    else:
        j = len(v["y"]) // 2
        tf, f = t[-1:], 0.5 * (d["f"][:, j - 1] + d["f"][:, j])[None]
    depth, width = melt_size(v, f)
    _lines(ax[1, 1], tf, [("depth", depth), ("width at the top", width)], "melt pool in the section y = 0", "mm", "t (s)")
    if mixing:
        tm = _series(mixing, "t") - mixing[0]["t"]
        _lines(ax[2, 0], tm, [("cov", _series(mixing, "cov"))], "tracer: variation in the liquid", "std / mean", "time since release (s)", log=True)
        _lines(ax[2, 1], tm, [("speed", _series(mixing, "u_max"))], "largest flow speed", "m/s", "time since release (s)")
    fig.savefig(out / "history.png")


def _arc_view(s, m):
    """The electrode plane of an arc result: coordinate along it (mm), height (mm), fields and the region to show."""
    cfg = s["scalars"]["config"] if "scalars" in s else s["arc"]
    tips = np.array(cfg["tips"]) * 1e3
    x, z = 1e3 * m["x"], 1e3 * m["z"]
    diag = diagonal(np.array(cfg["tips"]), (len(x), len(m["y"])))
    name = "diagonal" if diag else "y0"
    a = np.sqrt(2) * x if diag else x
    proj = (lambda v: np.stack([(v[0] + v[1]) / np.sqrt(2), v[2]])) if diag else (lambda v: v[np.array([0, 2])])
    gap = float(tips[:, 2].max())
    reach = min(float(np.abs(tips[:, :2]).max() * (np.sqrt(2) if diag else 1.0)) + 1.4 * gap, float(a.max()))
    return dict(a=a, z=z, x=x, y=1e3 * m["y"], name=name, proj=proj, reach=reach, top=min(1.7 * gap, float(z.max())), gap=gap,
                T=m[f"T_plane_{name}"], U=proj(m[f"u_plane_{name}"]), solid=m[f"solid_plane_{name}"] > 0.5)


def _rods(ax, r, solid):
    a, b = np.meshgrid(r.pa, r.pb)
    img = np.zeros((*a.shape, 4))
    img[..., :3] = (0.24, 0.22, 0.30)
    img[..., 3] = np.clip((Raster(r.a, r.b, len(r.pa), len(r.pb), r.lim)(solid) - 0.5) * 6 + 0.5, 0, 1)
    ax.imshow(img, extent=r.lim, interpolation="bilinear")
    return a, b, img[..., 3]


def arc_figures(out, s, m, name="fields.png"):
    from matplotlib.colors import LogNorm

    v = _arc_view(s, m)
    lim = (-v["reach"], v["reach"], 0.0, v["top"])
    aspect = v["top"] / (2 * v["reach"])
    r = Raster(v["a"], v["z"], 700, max(int(700 * aspect), 50), lim, ~v["solid"])
    fig = _figure(14, max(3.8 * aspect, 1.8) + 1.1, layout="constrained")
    ax = fig.subplots(1, 3, sharey=True)
    T = r(v["T"])
    ax[0].imshow(gas_image(T, (300.0, max(float(T.max()), 1e4))).astype(np.uint8), extent=lim, interpolation="bilinear")
    X, Z, rod = _rods(ax[0], r, v["solid"])
    cs = ax[0].contour(X, Z, np.where(rod > 0.3, np.nan, T) / 1e3, [10, 15], colors="w", linewidths=0.8)
    ax[0].clabel(cs, fmt="%g kK", fontsize=10)
    _bar(fig, ax[0], _ramp(ARGON), 0.3, max(float(T.max()), 1e4) / 1e3, "temperature (kK)")
    u = [r(c) for c in v["U"]]
    speed = np.where(rod > 0.3, np.nan, np.hypot(*u))
    im = ax[1].imshow(speed, extent=lim, cmap="viridis", vmin=0, interpolation="bilinear")
    xs, zs = np.linspace(lim[0], lim[1], 120), np.linspace(0, v["top"], 90)
    res = Raster(v["a"], v["z"], 120, 90, lim, ~v["solid"])
    inside = Raster(v["a"], v["z"], 120, 90, lim)(v["solid"])[::-1] > 0.3
    us = [np.ma.masked_where(inside, res(c)[::-1]) for c in v["U"]]
    fast = np.ma.filled(np.hypot(*us), 0.0)
    ax[1].streamplot(xs, zs, *us, color="w", linewidth=0.15 + 1.1 * np.sqrt(fast / max(fast.max(), 1e-30)), density=1.0, arrowsize=0.7)
    _rods(ax[1], r, v["solid"])
    _bar(fig, ax[1], "viridis", 0, float(np.nanmax(speed)), "speed (m/s)", norm=im.norm)
    J = np.sqrt((m[f"J_plane_{v['name']}"] ** 2).sum(0))
    j = np.where(rod > 0.3, np.nan, np.maximum(r(np.log10(np.maximum(J, 1.0))), 0.0))
    top = float(np.nanpercentile(j, 99.8))
    norm = LogNorm(10 ** (top - 3), 10**top)
    ax[2].imshow(10**j, extent=lim, cmap="magma", norm=norm, interpolation="bilinear")
    phi = np.where((rod > 0.3) | (T < 5000), np.nan, r(m[f"phi_plane_{v['name']}"]))  # where the gas conducts
    cs = ax[2].contour(X, Z, phi, 8, colors="w", linewidths=0.7, alpha=0.8)
    ax[2].clabel(cs, fmt="%.0f V", fontsize=10)
    _rods(ax[2], r, v["solid"])
    _bar(fig, ax[2], "magma", 0, 0, "current density (A/m²)", norm=norm)
    for a, title in zip(ax, ("temperature", "flow speed and streamlines", "current density and potential")):
        a.axhline(0, color="#ff8a4c", lw=2)
        a.set(title=title, xlabel=("diagonal x = y (mm)" if v["name"] == "diagonal" else "x (mm)"), aspect="equal", xlim=lim[:2], ylim=(-0.02 * v["top"], v["top"]))
    ax[0].set_ylabel("height above anode (mm)")
    fig.savefig(out / name)


def radial(x, y, q, r):
    """Mean of q[x, y] on circles of radius r about the axis."""
    from scipy.ndimage import map_coordinates

    a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    p = [np.interp(np.outer(r, f(a)), c, np.arange(len(c))) for c, f in ((x, np.cos), (y, np.sin))]
    return map_coordinates(np.asarray(q, float), p, order=1).mean(1)


def anode_figure(out, s, m):
    """Heat flux and current density into the anode, as maps and as means on circles about the axis."""
    v = _arc_view(s, m)
    x, y = v["x"], v["y"]
    mean = "anode_q_electron_mean" in m
    parts = {k: m.get(f"anode_q_{k}_mean", m[f"anode_q_{k}"]) / 1e6 for k in ("electron", "conduction", "radiation")}
    q, jz = sum(parts.values()), np.abs(m.get("anode_jz_mean", m["anode_jz"])) / 1e6
    reach = min(v["reach"], x.max(), y.max())
    lim = (-reach, reach, -reach, reach)
    r = Raster(x, y, 500, 500, lim)
    fig = _figure(10.5, 8.4, layout="constrained")
    ax = fig.subplots(2, 2, height_ratios=(1.6, 1))
    for a, field, cmap, label, title in ((ax[0, 0], q, "inferno", "MW/m²", "heat flux into the anode"), (ax[0, 1], jz, "magma", "A/mm²", "current density at the anode")):
        img = np.maximum(r(field), 0)
        im = a.imshow(img, extent=lim, cmap=cmap, vmin=0, vmax=float(img.max()) or 1.0, interpolation="bilinear")
        a.set(title=title + (", time mean" if mean else ""), xlabel="x (mm)", ylabel="y (mm)")
        _bar(fig, a, cmap, 0, 0, label, norm=im.norm)
    rr = np.linspace(0, reach, 200)
    _lines(ax[1, 0], rr, [("total", radial(x, y, q, rr))] + [(k, radial(x, y, p, rr)) for k, p in parts.items()], "heat flux, mean on circles", "MW/m²", "radius (mm)")
    _lines(ax[1, 1], rr, [("current", radial(x, y, jz, rr))], "current density, mean on circles", "A/mm²", "radius (mm)")
    fig.savefig(out / "anode.png")


def arc_history(out, s, cfg_local):
    h = s["history"]
    if cfg_local:  # pseudo-time: the march is an iteration, shown against the field updates
        n = s["scalars"]["convergence"]["field_updates"] if "convergence" in s["scalars"] else len(h)
        t, label = np.arange(1, len(h) + 1) * n / len(h), "field updates"
    else:
        t, label = np.cumsum(_series(h, "time")) * 1e3, "t (ms)"
    fig = _figure(10, 6, layout="constrained")
    ax = fig.subplots(2, 2)
    _lines(ax[0, 0], t, [("voltage", _series(h, "volts"))], "arc voltage", "V", label)
    _lines(ax[0, 1], t, [("peak", _series(h, "t_max", 1e-3))], "peak gas temperature", "kK", label)
    _lines(ax[1, 0], t, [("speed", _series(h, "u_max"))], "peak speed", "m/s", label)
    _lines(ax[1, 1], t, [("energy", np.abs(_series(h, "energy")))], "energy balance residual", "share of Joule power", label, log=True)
    fig.savefig(out / "history.png")


def exchange_figure(out, s, d):
    """What the arc and the pool exchange: heat, voltage and the temperature of the anode."""
    h = s["history"]
    t = _series(h, "t")
    fig = _figure(12, 3.6, layout="constrained")
    ax = fig.subplots(1, 3)
    _lines(ax[0], t, [("arc to anode plane", _series(h, "heat_arc", 1e-3)), ("onto the metal", _series(h, "heat_metal", 1e-3))], "heat passed to the pool", "kW", "t (s)")
    _lines(ax[1], t, [("voltage", _series(h, "volts"))], "arc voltage", "V", "t (s)")
    _lines(ax[2], t, [("metal, peak", _series(h, "T_max")), ("anode plane of the arc, peak", _series(h, "anode_T_max"))], "temperature passed back", "K", "t (s)")
    fig.savefig(out / "exchange.png")


# ------------------------------------------------------------------------------------------------ movie
def _video(path, frames, fps=24):
    """Write uint8 RGB frames as MP4 through ffmpeg, or as a half-size GIF without it. Returns the path written."""
    if shutil.which("ffmpeg"):
        first = next(frames)
        h, w = first.shape[:2]
        p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
                              "-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        p.stdin.write(first.tobytes())
        for f in frames:
            p.stdin.write(f.tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg failed")
        return path
    from PIL import Image

    small = [Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2)) for i, f in enumerate(frames) if i % 3 == 0]
    path = path.with_suffix(".gif")
    small[0].save(path, save_all=True, append_images=small[1:], duration=1000 * 3 // fps, loop=0)
    return path


def _place(fig, box, aspect):
    """Axes of width/height ratio `aspect` centred in box = (left, top, width, height) pixels; returns (axes, pixel box)."""
    W, H = (fig.get_size_inches() * fig.dpi).round().astype(int)
    left, top, w, h = box
    nw, nh = (w, int(w / aspect)) if w / aspect <= h else (int(h * aspect), h)
    left, top = left + (w - nw) // 2, top + (h - nh) // 2
    return fig.add_axes((left / W, 1 - (top + nh) / H, nw / W, nh / H)), (left, top, nw, nh)


def _pixels(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


class Strip:
    """History curves along the bottom of a movie: faint ahead of the time shown, bright up to it."""

    def __init__(self, fig, t, curves, unit):
        self.t, self.axes, self.lines = t, [], []
        for k, (title, y) in enumerate(curves):
            ax = fig.add_axes((0.055 + k * 0.32, 0.085, 0.27, 0.14))
            line, = ax.plot(t, y, color=SERIES[k], lw=2)
            ax.set_title(title, fontsize=12)
            ax.tick_params(labelsize=10)
            ax.set_xlabel(unit, fontsize=10, labelpad=1)
            ax.grid(True, lw=0.5)
            self.axes.append(ax), self.lines.append(line)

    def layers(self, fig):
        for line in self.lines:
            line.set_alpha(0.25)
        faint = _pixels(fig)
        for line in self.lines:
            line.set_alpha(1.0)
        self.bright = _pixels(fig)
        H = faint.shape[0]
        self.boxes = []
        for ax in self.axes:
            b = ax.get_window_extent()
            self.boxes.append((int(b.x0), int(H - b.y1) - 2, int(b.x1) + 1, int(H - b.y0), ax))
        return faint

    def onto(self, frame, t):
        for x0, y0, x1, y1, ax in self.boxes:
            x = int(np.clip(ax.transData.transform((t, 0))[0], x0, x1))
            frame[y0:y1, x0:x] = self.bright[y0:y1, x0:x]
            frame[y0:y1, max(x - 1, x0):x + 1] = (244, 241, 250)


def _clock(text, size=30):
    from matplotlib import font_manager
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    im = Image.new("RGB", (240, size + 12), NIGHT)
    ImageDraw.Draw(im).text((4, 2), text, font=font, fill=INK)
    return np.asarray(im)


def _times(t, n):
    """Index pairs and weights that play the snapshot times t uniformly over n video frames."""
    now = np.linspace(t[0], t[-1], n)
    k = np.clip(np.searchsorted(t, now, "right") - 1, 0, len(t) - 2)
    return now, k, np.clip((now - t[k]) / np.maximum(t[k + 1] - t[k], 1e-30), 0, 1)


def pool_movie(out, s, d, frames, n=192):
    v = _pool_view(s, d)
    v = _zoom(v, frames["f"], frames["f_top"])
    fig = _figure(12.8, 7.2, dpi=100)
    aspect = 2 * v["half"] / (v["H"] - v["z0"])
    ax, box = _place(fig, (60, 70, 650 if v["top"] else 1100, 420), aspect)
    sec, _, _ = _section(v, box[2], box[3])
    panels = [(ax, box, sec)]
    ax.set(xlim=sec.lim[:2], ylim=(v["z0"] or -0.06 * v["H"], v["H"]), title="section y = 0", xlabel="x (mm)", ylabel="height (mm)")
    if not v["z0"]:  # the hearth
        ax.axhspan(-0.06 * v["H"], 0, color=COPPER)
    rng = _T_range(s, frames["T"], frames["f"])
    disc = None
    if v["top"]:
        ax2, box2 = _place(fig, (790, 70, 360, 420), 1.0)
        top = Raster(v["x"], v["y"], box2[2], box2[3], (-v["r"], v["r"], -v["r"], v["r"]), v["metal"])
        disc = _disc(v, top)[..., None]
        panels.append((ax2, box2, top))
        ax2.set(xlim=top.lim[:2], ylim=top.lim[2:], title="top surface", xlabel="x (mm)", ylabel="y (mm)")
    for k, (stops, lo, hi, label) in enumerate(((LIQUID, *rng, "liquid (K)"), (SOLID, 300.0, rng[0], "solid (K)"))):
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        cax = fig.add_axes((0.915, 0.62 - 0.30 * k, 0.012, 0.25))
        fig.colorbar(ScalarMappable(Normalize(lo, hi), _ramp(stops)), cax=cax, label=label)
        cax.tick_params(labelsize=10)
    h = s["history"]
    strip = Strip(fig, _series(h, "t"), [("melted (%)", _series(h, "melt_fraction", 100)), ("peak temperature (K)", _series(h, "T_max")),
                                         ("arc power (kW)", _series(h, "P_arc", 1e-3))], "t (s)")
    base = strip.layers(fig)
    speed = np.percentile(np.hypot(frames["U"][:, 0], frames["U"][:, 1]), 99.5) * 1e3 or 1.0
    tracers = [Tracers(sec, speed, 900)]
    if v["top"]:
        tracers.append(Tracers(panels[1][2], speed, 700, seed=2))
    now, k, w = _times(frames["t"], n)

    def draw():
        for i in range(len(now)):
            mix = lambda key: (1 - w[i]) * frames[key][k[i]] + w[i] * frames[key][k[i] + 1]
            frame = base.copy()
            strip.onto(frame, now[i])
            for p, (_, (left, up, pw, ph), r) in enumerate(panels):
                T, f, U = (mix(q) for q in (("T", "f", "U") if p == 0 else ("T_top", "f_top", "U_top")))
                live = (f > 0.5) & (v["row"][:, None] if p == 0 else v["metal"])
                liquid = r(f, 0.8)
                img = melt_image(r(T), liquid, rng)
                tracers[p].step(1e3 * U, live)
                tracers[p].draw(img, (liquid > 0.55).astype(np.float32))
                if p:
                    img = img * disc + np.array([13, 10, 20], np.float32) * (1 - disc)
                frame[up:up + ph, left:left + pw] = np.clip(img, 0, 255)
            label = _clock(f"t = {now[i]:.2f} s")
            frame[8:8 + label.shape[0], 20:20 + label.shape[1]] = label
            yield frame
    return _video(out / "movie.mp4", draw())


def arc_movie(out, s, m, frames, n=192):
    v = _arc_view(s, m)
    fig = _figure(12.8, 7.2, dpi=100)
    lim = (-v["reach"], v["reach"], 0.0, v["top"])
    ax, box = _place(fig, (60, 70, 700, 420), 2 * v["reach"] / v["top"])
    sec = Raster(v["a"], v["z"], box[2], box[3], lim, ~v["solid"])
    ax.set(xlim=lim[:2], ylim=(-0.05 * v["top"], v["top"]), title="electrode plane", xlabel="diagonal x = y (mm)" if v["name"] == "diagonal" else "x (mm)", ylabel="height (mm)")
    ax.axhspan(-0.05 * v["top"], 0, color=COPPER)
    ax2, box2 = _place(fig, (810, 70, 360, 420), 1.0)
    reach = min(v["reach"], v["x"].max())
    top = Raster(v["x"], v["y"], box2[2], box2[3], (-reach, reach, -reach, reach))
    ax2.set(xlim=top.lim[:2], ylim=top.lim[2:], title="just above the anode", xlabel="x (mm)", ylabel="y (mm)")
    Tmax = max(float(np.percentile(frames["T"], 99.8)), 1e4)
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    cax = fig.add_axes((0.925, 0.34, 0.012, 0.5))
    fig.colorbar(ScalarMappable(Normalize(0.3, Tmax / 1e3), _ramp(ARGON)), cax=cax, label="temperature (kK)")
    h = s["history"]
    strip = Strip(fig, np.cumsum(_series(h, "time")) * 1e3, [("arc voltage (V)", _series(h, "volts")), ("peak temperature (kK)", _series(h, "t_max", 1e-3)),
                                                              ("peak speed (m/s)", _series(h, "u_max"))], "t (ms)")
    base = strip.layers(fig)
    solid = Raster(v["a"], v["z"], box[2], box[3], lim)(v["solid"])
    rod = np.clip((solid - 0.5) * 6 + 0.5, 0, 1)[..., None]
    tracer = Tracers(sec, np.percentile(np.hypot(*np.moveaxis(frames["U"], 1, 0)), 99.5) * 1e3, 1100, life=30)
    now, k, w = _times(frames["t"] * 1e3, n)

    def draw():
        for i in range(len(now)):
            mix = lambda key: (1 - w[i]) * frames[key][k[i]] + w[i] * frames[key][k[i] + 1]
            frame = base.copy()
            strip.onto(frame, now[i])
            T = mix("T")
            img = gas_image(sec(T), (300.0, Tmax))
            tracer.step(1e3 * mix("U"), ~v["solid"] & (T > 3000))
            tracer.draw(img, 1 - rod[..., 0])
            img = img * (1 - rod) + np.array([61, 56, 77], np.float32) * rod
            for (left, up, pw, ph), rgb in ((box, img), (box2, gas_image(top(mix("T_top")), (300.0, Tmax)))):
                frame[up:up + ph, left:left + pw] = np.clip(rgb, 0, 255)
            label = _clock(f"t = {now[i]:.3f} ms")
            frame[8:8 + label.shape[0], 20:20 + label.shape[1]] = label
            yield frame
    return _video(out / "movie.mp4", draw())


# ------------------------------------------------------------------------------------------------ the whole folder
def draw(out):
    """Write the figures, and with ``frames.npz`` the movie, of the result folder `out`; returns their paths."""
    import matplotlib

    out = Path(out)
    kind, s, d, m, frames = read(out)
    names = []
    with matplotlib.rc_context(STYLE):
        if kind == "arc":
            local = s["scalars"].get("config", {}).get("local_time", True)
            if m:  # a diverged run has its history only
                arc_figures(out, s, m), anode_figure(out, s, m)
                names += ["fields.png", "anode.png"]
            if s["history"]:
                arc_history(out, s, local)
                names.append("history.png")
            if m and frames:
                names.append(arc_movie(out, s, m, frames).name)
        else:
            pool_figures(out, s, d), pool_history(out, s, d, frames)
            names += ["section.png", "history.png"]
            if kind == "coupled":
                exchange_figure(out, s, d)
                names.append("exchange.png")
                if m:
                    arc_figures(out, s, m, "arc.png"), anode_figure(out, s, m)
                    names += ["arc.png", "anode.png"]
            if frames:
                names.append(pool_movie(out, s, d, frames).name)
    return [out / n for n in names]
