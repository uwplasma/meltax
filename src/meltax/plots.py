"""Figures and movie of a run, drawn from the files in its result folder.

:func:`draw` reads ``summary.json``, ``fields.npz``, ``maps.npz`` and, for the movie, ``frames.npz``. :class:`Frames`
collects the planes that go into ``frames.npz`` while a run is under way; it only reads the state. Matplotlib is
imported when something is drawn, not with meltax.
"""
import json
import shutil
import subprocess
from contextlib import suppress
from functools import lru_cache, partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

NIGHT, INK, SOFT, COPPER = "#0d0a14", "#f4f1fa", "#aba3ba", "#7a4426"
ROD, ROD_EDGE = "#3d384d", "#b9b2cc"
SERIES = ("#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b")  # categorical, checked on NIGHT
ARGON = ("#0d0a14", "#170c33", "#2c1469", "#4b27b8", "#6846ec", "#8067ff", "#a6a2ff", "#cfe0ff", "#ffffff")
LIQUID = ("#4a0f0c", "#7c1a0c", "#ad2c0b", "#d8470f", "#f26f1d", "#ff9f3a", "#ffd08a", "#fff4da")
SOLID = ("#20222e", "#3a3f52", "#5a6178", "#868da3")
# every file a run or its drawing writes beside summary.json and fields.npz: a new result removes these, and only these
GENERATED = ("fields.png", "anode.png", "arc.png", "section.png", "history.png", "movie.mp4", "movie.part.mp4", "frames.npz", "maps.npz")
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


def midplane(a, axis=-2):
    """`a` at y = 0, its axis `axis` running across y: the middle cells for an odd number, else the mean of two."""
    n = a.shape[axis]
    return 0.5 * (a.take((n - 1) // 2, axis) + a.take(n // 2, axis))


@partial(jax.jit, static_argnums=0)
def pool_frame(pool, s):
    """Section y = 0 and top cells of a pool state."""
    T, f = pool.thermo(s["h"], s["c"])
    return dict(t=s["t"], T=midplane(T), f=midplane(f), U=midplane(s["U"][np.array([0, 2])]), T_top=T[..., -1], f_top=f[..., -1], U_top=s["U"][:2, ..., -1])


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


def _blend(img, colour, cover):
    """`img` with `colour` (hex) laid over it where `cover` (0 to 1) says so."""
    rgb = np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], np.float32)
    return img + (rgb - img) * cover[..., None]


def _line(q, level, gy, gx, width=1.6):
    """Anti-aliased cover (0 to 1) of the line q = level, given the image gradient of q."""
    g = np.hypot(gx, gy)
    return np.clip(width - np.abs(q - level) / np.maximum(g, 1e-6), 0, 1) * (g > 1e-3)


def melt_image(T, f, T_range):
    """RGB (float, 0 to 255) of a temperature image with the solid in slate, the liquid in the metal ramp and the melt
    front (liquid fraction one half) as a line."""
    gy, gx = np.gradient(f)
    liquid = np.clip((f - 0.5) / np.maximum(np.hypot(gx, gy), 1e-6) + 0.5, 0, 1)[..., None]
    rgb = _colour(_ramp(SOLID), T, 300.0, T_range[0]) * (1 - liquid) + _colour(_ramp(LIQUID), T, *T_range) * liquid
    return _blend(rgb, "#fff0e0", _line(f, 0.5, gy, gx))


def gas_image(T, T_max):
    """RGB of a gas temperature image with isotherms every 2500 K above 5000 K."""
    gy, gx = np.gradient(T)
    level = np.clip(np.round(T / 2500.0) * 2500.0, 5000.0, T_max)  # the nearest isotherm of each pixel
    return _blend(_colour(_ramp(ARGON), T, 300.0, T_max), "#ebe6ff", 0.2 * _line(T, level, gy, gx))


class Tracers:
    """Short streaks carried by the velocity on a Raster; they are reseeded when old or out of the fluid."""

    def __init__(self, r, speed, n, life=36, tail=10, seed=1):
        """`speed`: a high velocity (lengths of the grid per second) that moves a tracer about 5 pixels per frame."""
        self.r, self.life, self.tail, self.rng = r, life, tail, np.random.default_rng(seed)
        self.px = (r.lim[1] - r.lim[0]) / len(r.pa)
        self.dt = 5 * self.px / max(speed, 1e-30)
        self.p = self._seed(n)
        self.age = self.rng.integers(0, life, n)
        self.path = np.repeat(self.p[None], tail, 0)

    def _seed(self, n):
        return self.rng.uniform(self.r.lim[::2], self.r.lim[1::2], (n, 2))

    def step(self, U, live):
        """U: (2, len(a), len(b)) velocity; live: the same grid, true in the fluid."""
        from scipy.ndimage import map_coordinates

        def at(F, p):
            i = [np.interp(p[:, d], c, np.arange(len(c))) for d, c in enumerate((self.r.a, self.r.b))]
            return map_coordinates(F, i, order=1, mode="nearest")
        vel = lambda p: np.stack([at(U[0], p), at(U[1], p)], 1)
        live = live.astype(np.float32)
        self.p = self.p + self.dt * vel(self.p + 0.5 * self.dt * vel(self.p))
        self.age += 1
        new = (self.age >= self.life) | (at(live, self.p) < 0.6)
        self.p[new] = self._seed(new.sum())
        self.age[new] = np.where(at(live, self.p[new]) < 0.6, self.life, 0)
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


# ------------------------------------------------------------------------------------------------ figure parts
def _figure(w, h, dpi=150, **kw):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(w, h), dpi=dpi, **kw)
    FigureCanvasAgg(fig)
    return fig


def _box(fig, left, top, w, h):
    """Axes at a fixed place, in inches from the top left corner."""
    W, H = fig.get_size_inches()
    return fig.add_axes((left / W, 1 - (top + h) / H, w / W, h / H))


def _bar(fig, box, cmap, label, lo=0.0, hi=1.0, norm=None, size=None):
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    cax = _box(fig, *box)
    fig.colorbar(ScalarMappable(norm or Normalize(lo, hi), cmap), cax=cax, label=label)
    if size:
        cax.tick_params(labelsize=size)
        cax.yaxis.label.set_size(size)


def _curves(ax, t, curves, title, ylabel, xlabel, log=False, mark=None):
    """The time curves {name: values}; `mark` = (name, value) adds a level."""
    for k, (name, y) in enumerate(curves.items()):
        ax.plot(t, y, color=SERIES[k], label=name, marker="o" if len(t) < 12 else None, ms=5)
    if mark:
        ax.axhline(mark[1], color=SOFT, lw=1, ls="--", label=mark[0])
    log = log and any((np.asarray(y) > 0).any() for y in curves.values())
    ax.set(title=title, ylabel=ylabel, xlabel=xlabel, yscale="log" if log else "linear")
    ax.grid(True, lw=0.6)
    if len(curves) > 1 or mark:
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi * (hi / lo) ** 0.3 if log else hi + 0.4 * (hi - lo))  # room for the legend above the curves
        ax.legend(fontsize=10, ncols=2, loc="upper left")


def _series(history, key, scale=1.0):
    return np.array([h.get(key, np.nan) for h in history], float) * scale


# ------------------------------------------------------------------------------------------------ pools
def _pool_view(s, d, f, f_top):
    """Coordinates (mm), masks and shown region of a pool result. The view narrows to the melt when it is small against
    the metal; f[..., x, z] and f_top[..., x, y] are the liquid fractions of the section and the top over the run."""
    x, y, z = 1e3 * d["x"], 1e3 * d["y"], 1e3 * d["z"]
    R, H = 1e3 * s["R"], 1e3 * s["H"]
    metal = d["metal"] > 0.5
    row = midplane(metal, -1) > 0
    half = x[row].max() + 0.5 * (x[1] - x[0])  # the wall of the section (the staircase of the cells)
    round_top = not metal.all() and len(y) >= 8
    v = dict(x=x, y=y, z=z, R=R, H=H, metal=metal, row=row, half=half, z0=0.0, r=R if round_top else half, top=len(y) >= 8, round=round_top)
    liquid = (np.asarray(f) > 0.5).reshape(-1, len(x), len(z)).any(0) & row[:, None]
    surface = (np.asarray(f_top) > 0.5).reshape(-1, len(x), len(y)).any(0) & metal
    if not liquid.any():
        return v
    reach = np.hypot(*np.meshgrid(x, y, indexing="ij"))[surface].max() if surface.any() else np.abs(x)[liquid.any(1)].max()
    half = 1.7 * (reach + x[1] - x[0])
    if half > 0.7 * v["half"]:
        return v
    depth = H - z[liquid.any(0)].min()
    return dict(v, half=half, r=half, z0=max(0.0, H - float(np.clip(2.2 * depth, 2 * half / 3, 2 * half / 1.6))))


def _panel(v, surface, na, nb):
    """The raster of the section or of the top surface on na x nb pixels, and the cover of the round button on it."""
    if not surface:
        return Raster(v["x"], v["z"], na, nb, (-v["half"], v["half"], v["z0"], v["H"]), np.repeat(v["row"][:, None], len(v["z"]), 1)), None
    r = Raster(v["x"], v["y"], na, nb, (-v["r"], v["r"], -v["r"], v["r"]), v["metal"])
    if not v["round"]:
        return r, None
    return r, np.clip((v["R"] - np.hypot(*np.meshgrid(r.pa, r.pb))) * na / (2 * v["r"]) + 0.5, 0, 1).astype(np.float32)


def _image(r, disc, T, f, rng):
    liquid = r(f, 0.8)
    img = melt_image(r(T), liquid, rng)
    return (img if disc is None else _blend(img, NIGHT, 1 - disc)), liquid


def _T_range(T, f):
    """Limits of the metal ramp: the melting range of the case and the hottest liquid drawn."""
    liquid, mushy = T[f > 0.5], (f > 0.05) & (f < 0.95)
    lo = float(T[mushy].mean()) if mushy.any() else float(liquid.min() if liquid.size else T.max())
    return lo, max(float(liquid.max()) if liquid.size else lo, lo + 100.0)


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


def _arrows(ax, r, U, live, ref, inches):
    """Flow arrows on one scale: the speed `ref` is 0.3 inch long on a panel `inches` wide. An arrow whose tip would
    leave the melt is shortened, or dropped."""
    shown = [np.nonzero((c >= lo) & (c <= hi))[0] for c, lo, hi in ((r.a, *r.lim[:2]), (r.b, *r.lim[2:]))]
    pick = [i[max(1, len(i) // k) // 2:: max(1, len(i) // k)] for i, k in zip(shown, (14, 7))]
    a, b = np.meshgrid(r.a[pick[0]], r.b[pick[1]], indexing="ij")
    u = U[:, pick[0]][:, :, pick[1]] * live[pick[0]][:, pick[1]]
    u = u * np.minimum(1.0, 1.5 * ref / np.maximum(np.hypot(*u), 1e-30))
    per_speed = 0.3 / ref * (r.lim[1] - r.lim[0]) / inches  # data length of an arrow of unit speed

    def inside(k):
        i = [np.clip(np.searchsorted(0.5 * (c[1:] + c[:-1]), p + k * q * per_speed), 0, len(c) - 1) for p, q, c in ((a, u[0], r.a), (b, u[1], r.b))]
        return live[i[0], i[1]] & (a + k * u[0] * per_speed >= r.lim[0]) & (a + k * u[0] * per_speed <= r.lim[1]) & (b + k * u[1] * per_speed >= r.lim[2]) & (b + k * u[1] * per_speed <= r.lim[3])
    k = np.where(inside(1.0), 1.0, np.where(inside(0.5), 0.5, np.nan))
    u = np.where(np.hypot(*u) > 0.05 * ref, u * k, np.nan)
    return ax.quiver(a, b, u[0], u[1], color="w", units="inches", scale_units="inches", scale=ref / 0.3, width=0.014, edgecolor="#201018", linewidth=0.3)


def _end(s):
    """The time of the fields of a pool or coupled run: a pool's are those after its mixing stage."""
    return s["final"]["t"] if "final" in s else s["history"][-1]["t"]


def _bars(v, f, f_top, rng):
    """The colour bars (ramp, label, limits) of what either panel shows: liquid, solid or both."""
    shown = np.concatenate([np.asarray(f)[..., v["row"], :].ravel(), np.asarray(f_top)[..., v["metal"]].ravel() if v["top"] else []])
    bars = [(LIQUID, "liquid (K)", *rng)] if (shown > 0.5).any() else []
    return bars + ([(SOLID, "solid (K)", 300.0, rng[0])] if (shown <= 0.5).any() else [])


def pool_figures(out, s, d, title):
    T, f, U = d["T"], d["f"], d["U"]
    v = _pool_view(s, d, midplane(f), f[..., -1])
    aspect = 2 * v["half"] / (v["H"] - v["z0"])
    h = min(7.6 / (aspect + v["top"]), 4.5)  # height of the panels in inches: the section and a square top view
    w = h * aspect
    liquid = T[v["metal"]][f[v["metal"]] > 0.5]
    rng = _T_range(T[v["metal"]], f[v["metal"]])
    U2, live = [midplane(U[np.array([0, 2])]), U[:2, ..., -1]], [midplane(f) > 0.5, (f[..., -1] > 0.5) & v["metal"]]
    speeds = np.concatenate([np.hypot(*u)[m] for u, m in zip(U2[:1 + v["top"]], live)])
    ref = float(np.percentile(speeds, 95)) if speeds.size and speeds.max() > 0 else 1.0
    bars = _bars(v, midplane(f), f[..., -1], rng)
    right = 0.8 + w + (0.9 + h if v["top"] else 0)  # the right edge of the last panel
    fig = _figure(max(right + 1.1 * len(bars) + 0.1, 7.0), h + 1.7)
    panels = [(0.8, w, False, (midplane(T), midplane(f)), "section y = 0", "height above hearth (mm)")]
    if v["top"]:
        panels.append((0.8 + w + 0.9, h, True, (T[..., -1], f[..., -1]), "top cells", "y (mm)"))
    for i, (left, pw, surface, fields, name, ylabel) in enumerate(panels):
        ax = _box(fig, left, 1.0, pw, h)
        r, disc = _panel(v, surface, int(pw * 150), int(h * 150))
        ax.imshow(_image(r, disc, *fields, rng)[0].astype(np.uint8), extent=r.lim, interpolation="bilinear", aspect="auto")
        if liquid.size:
            q = _arrows(ax, r, U2[i], live[i], ref, pw)
            if not i:
                ax.quiverkey(q, (left + pw - 1.3) / fig.get_figwidth(), 1 - 0.72 / fig.get_figheight(), ref, f"{1e3 * ref:.3g} mm/s", labelpos="E",
                             coordinates="figure", fontproperties=dict(size=11))
        ax.set(title=name, xlabel="x (mm)", ylabel=ylabel, xlim=r.lim[:2], ylim=r.lim[2:])
    for k, (stops, label, lo, hi) in enumerate(bars):
        _bar(fig, (right + 0.12 + 1.1 * k, 1.0, 0.13, h), _ramp(stops), label, lo, hi)
    fig.suptitle(f"{title}, t = {_end(s):.3g} s: temperature, melt front and flow", x=0.01, ha="left")
    fig.savefig(out / "section.png")


def pool_history(out, s, d, frames, title):
    h = s["history"]
    t = _series(h, "t")
    fig = _figure(11, 6.6, layout="constrained")
    ax = fig.subplots(2, 2)
    _curves(ax[0, 0], t, {"melt": _series(h, "melt_fraction", 100)}, "melted fraction of the metal", "%", "t (s)")
    surf = {"surface, hottest": _series(h, "T_surf_max"), "surface, mean": _series(h, "T_surf_mean")}
    boil = s.get("T_boil")
    mark = ("boiling point", boil) if boil and np.nanmax(surf["surface, hottest"]) > 0.6 * boil else None
    _curves(ax[0, 1], t, surf, "surface temperature", "K", "t (s)", mark=mark)
    p = {k: _series(h, k, 1e-3) for k in ("P_arc", "P_hearth", "P_side", "P_rad")}
    _curves(ax[1, 0], t, {"arc, into the top": p["P_arc"], "hearth": p["P_hearth"], "top: radiation, evaporation": p["P_rad"],
                          "side radiation": p["P_side"], "stored": p["P_arc"] - p["P_hearth"] - p["P_rad"] - p["P_side"]}, "power balance", "kW", "t (s)")
    if "metal" in d:  # the melt size needs the grid, which a run without figures does not keep
        tf, f = (frames["t"], frames["f"]) if frames else (np.array([_end(s)]), midplane(d["f"])[None])
        depth, width = melt_size(_pool_view(s, d, f, d["f"][..., -1]), f)
        _curves(ax[1, 1], tf, {"depth": depth, "width at the top": width}, "melt pool in the section y = 0", "mm", "t (s)")
    else:
        ax[1, 1].remove()
    fig.suptitle(title, x=0.01, ha="left")
    fig.savefig(out / "history.png")


# ------------------------------------------------------------------------------------------------ arcs
def _arc_view(s, m):
    """The electrode plane of an arc result: coordinate along it (mm), height (mm), fields, the region to show and the
    outlines of the rods the plane cuts."""
    cfg = s["scalars"]["config"] if "scalars" in s else s["arc"]
    tips = np.array(cfg["tips"]) * 1e3
    x, z, y = 1e3 * m["x"], 1e3 * m["z"], 1e3 * m["y"]
    diag = diagonal(np.array(cfg["tips"]), (len(x), len(y)))
    name = "diagonal" if diag else "y0"
    a = np.sqrt(2) * x if diag else x
    proj = (lambda v: np.stack([(v[0] + v[1]) / np.sqrt(2), v[2]])) if diag else (lambda v: v[np.array([0, 2])])
    basis = np.array([[1, 1, 0], [0, 0, np.sqrt(2)], [-1, 1, 0]]) / np.sqrt(2) if diag else np.array([[1.0, 0, 0], [0, 0, 1], [0, 1, 0]])
    gap = float(tips[:, 2].max())
    reach = min(float(np.abs(tips[:, :2]).max() * (np.sqrt(2) if diag else 1.0)) + 1.1 * gap, float(a.max()))
    return dict(a=a, z=z, x=x, y=y, name=name, reach=reach, top=min(1.8 * gap, float(z.max())), rods=_rods(cfg, basis), grown=partial(_rods, cfg, basis),
                T=m[f"T_plane_{name}"], U=proj(m[f"u_plane_{name}"]), solid=m[f"solid_plane_{name}"] > 0.5,
                xlabel="diagonal x = y (mm)" if diag else "x (mm)")


def _rods(cfg, basis, grow=0.0):
    """Outlines (mm) of the cones on their rods in the plane spanned by basis[0], basis[1]; basis[2] is its normal."""
    if "rod_radius" not in cfg:
        return []
    R, flat = 1e3 * cfg["rod_radius"] + grow, 1e3 * cfg["tip_radius"] + grow
    shoulder = (1e3 * (cfg["rod_radius"] - cfg["tip_radius"])) / np.tan(np.deg2rad(cfg["cone_half_angle"]))
    polygons = []
    for tip, axis in zip(np.array(cfg["tips"]) * 1e3, np.array(cfg["axes"])):
        a, b, off = basis @ tip
        da, db, out_of_plane = basis @ axis
        if abs(off) >= R or abs(out_of_plane) > 0.1:
            continue
        t, d = np.array([a, b]), np.array([da, db]) / np.hypot(da, db)
        n = np.array([-d[1], d[0]])
        cut = lambda r: np.sqrt(max(r**2 - off**2, 0.0))
        half = [(-grow, cut(flat)), (shoulder, cut(R)), (100.0, cut(R))]
        polygons.append(np.array([t + d * s + n * w for s, w in half] + [t + d * s - n * w for s, w in half[::-1]]))
    return polygons


def _cover(polygons, r, n=3):
    """Cover (0 to 1) of the polygons on the pixels of the raster r, from n x n points in each pixel."""
    from matplotlib.path import Path as Outline

    h, w = len(r.pb), len(r.pa)
    da, db = (r.lim[1] - r.lim[0]) / (w * n), (r.lim[3] - r.lim[2]) / (h * n)
    points = np.stack(np.meshgrid(r.lim[0] + (np.arange(w * n) + 0.5) * da, r.lim[3] - (np.arange(h * n) + 0.5) * db), -1).reshape(-1, 2)
    inside = np.zeros(len(points), bool)
    for p in polygons:
        inside |= Outline(p).contains_points(points)
    return inside.reshape(h, n, w, n).mean((1, 3)).astype(np.float32)


def _plane(v, na, nb):
    """The raster of the electrode plane on na x nb pixels."""
    return Raster(v["a"], v["z"], na, nb, (-v["reach"], v["reach"], 0.0, v["top"]), ~v["solid"])


def _floor(v, n):
    """The raster of the anode, or of the cells above it, on n x n pixels."""
    reach = min(v["reach"], v["x"].max(), v["y"].max())
    return Raster(v["x"], v["y"], n, n, (-reach, reach, -reach, reach))


def arc_figures(out, s, m, title, name="fields.png"):
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Polygon

    v = _arc_view(s, m)
    w = 7.4
    h = w * v["top"] / (2 * v["reach"])
    r = _plane(v, 1100, int(1100 * h / w))
    lim = r.lim
    fig = _figure(w + 2.1, 3 * (h + 0.5) + 1.0)
    ax = [_box(fig, 0.8, 0.85 + k * (h + 0.5), w, h) for k in range(3)]
    bars = [(0.8 + w + 0.12, 0.85 + k * (h + 0.5), 0.14, h) for k in range(3)]
    X, Z = np.meshgrid(r.pa, r.pb)
    blocked = _cover(v["rods"], r, 1) > 0.5 if v["rods"] else np.zeros(X.shape, bool)

    def labels(a, contour, fmt):
        for text in a.clabel(contour, fmt=fmt, fontsize=10):
            x, y = text.get_position()
            if abs(x) > 0.9 * v["reach"] or not 0.1 * v["top"] < y < 0.9 * v["top"]:
                text.remove()  # it would be cut at the edge
    T = r(v["T"])
    hi = max(float(T.max()), 2e4)  # one scale for arcs below 20 kK
    ax[0].imshow(gas_image(T, hi).astype(np.uint8), extent=lim, interpolation="bilinear")
    labels(ax[0], ax[0].contour(X, Z, np.where(blocked, np.nan, T) / 1e3, [10, 15], colors="w", linewidths=0.8), "%g kK")
    _bar(fig, bars[0], _ramp(ARGON), "temperature (kK)", 0.3, hi / 1e3)
    speed = np.hypot(*[r(c) for c in v["U"]])
    top = float(speed[~blocked].max()) or 1.0
    ax[1].imshow(speed, extent=lim, cmap="viridis", vmin=0, vmax=top, interpolation="bilinear")
    coarse = _plane(v, 150, 90)
    mask = _cover(v["rods"], coarse, 1)[::-1] > 0.5 if v["rods"] else False
    us = [np.ma.masked_where(mask, coarse(c)[::-1]) for c in v["U"]]
    fast = np.ma.filled(np.hypot(*us), 0.0)
    ax[1].streamplot(np.linspace(*lim[:2], 150), np.linspace(*lim[2:], 90), *us, color="w",
                     linewidth=0.15 + 1.1 * np.sqrt(fast / max(fast.max(), 1e-30)), density=(1.8, 0.8), arrowsize=0.7)
    _bar(fig, bars[1], "viridis", "in-plane speed (m/s)", 0, top)
    J = np.sqrt((m[f"J_plane_{v['name']}"] ** 2).sum(0))
    j = np.maximum(r(np.log10(np.maximum(J, 1.0))), 0.0)
    peak = float(np.percentile(j[~blocked], 99.8))
    norm = LogNorm(10 ** (peak - 3), 10**peak)
    ax[2].imshow(10**j, extent=lim, cmap="magma", norm=norm, interpolation="bilinear")
    phi = np.where(blocked | (T < 5000), np.nan, r(m[f"phi_plane_{v['name']}"]))  # where the gas conducts
    labels(ax[2], ax[2].contour(X, Z, phi, 8, colors="w", linewidths=0.7, alpha=0.8), "%.0f V")
    _bar(fig, bars[2], "magma", "current density (A/m²)", norm=norm)
    for a, name_ in zip(ax, ("temperature", "in-plane flow speed and streamlines", "current density and potential")):
        for p in v["rods"]:
            a.add_patch(Polygon(p, fc=ROD, ec=ROD_EDGE, lw=1.0, zorder=3))
        a.axhline(0, color="#ff8a4c", lw=2)
        a.set(title=name_, ylabel="height (mm)", aspect="auto", xlim=lim[:2], ylim=(-0.02 * v["top"], v["top"]))
        a.tick_params(labelbottom=a is ax[2])
    ax[2].set_xlabel(v["xlabel"])
    if "scalars" not in s:
        head = f"{title}: the arc at the last exchange"
    elif not s["scalars"]["config"].get("local_time", True):
        head = f"{title}, t = {1e3 * sum(h['time'] for h in s['history']):.3g} ms"
    else:  # pseudo-time: a steady state only if the stop test was met
        head = f"{title}, " + ("steady state" if s["scalars"].get("convergence", {}).get("converged") else "last iterate, not converged")
    fig.suptitle(head, x=0.01, ha="left")
    fig.savefig(out / name)


def radial(x, y, q, r):
    """Mean of q[x, y] on circles of radius r about the axis."""
    from scipy.ndimage import map_coordinates

    a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    p = [np.interp(np.outer(r, f(a)), c, np.arange(len(c))) for c, f in ((x, np.cos), (y, np.sin))]
    return map_coordinates(np.asarray(q, float), p, order=1).mean(1)


def anode_figure(out, s, m, title):
    """Heat flux and current density into the anode, as maps and as means on circles about the axis."""
    v = _arc_view(s, m)
    x, y = v["x"], v["y"]
    parts = {k: m[f"anode_q_{k}"] / 1e6 for k in ("electron", "conduction", "radiation")}  # all of the final state, so they add up
    q, jz = sum(parts.values()), np.abs(m["anode_jz"]) / 1e6
    r = _floor(v, 500)
    lim, reach = r.lim, r.lim[1]
    fig = _figure(10.5, 8.4, layout="constrained")
    ax = fig.subplots(2, 2, height_ratios=(1.6, 1))
    for a, field, cmap, label, name in ((ax[0, 0], q, "inferno", "MW/m²", "heat flux, final"), (ax[0, 1], jz, "magma", "|j_z| (A/mm²)", "normal current, final")):
        img = np.maximum(r(field), 0)
        im = a.imshow(img, extent=lim, cmap=cmap, vmin=0, vmax=float(img.max()) or 1.0, interpolation="bilinear")
        a.set(title=name, xlabel="x (mm)", ylabel="y (mm)")
        fig.colorbar(im, ax=a, label=label, shrink=0.9)
    rr = np.linspace(0, reach, 200)
    _curves(ax[1, 0], rr, {"total": radial(x, y, q, rr), **{k: radial(x, y, p, rr) for k, p in parts.items()}}, "heat flux, mean on circles", "MW/m²", "radius (mm)")
    _curves(ax[1, 1], rr, {"current": radial(x, y, jz, rr)}, "current density, mean on circles", "A/mm²", "radius (mm)")
    fig.suptitle(title, x=0.01, ha="left")
    fig.savefig(out / "anode.png")


def arc_history(out, s, title):
    h = s["history"]
    if s["scalars"].get("config", {}).get("local_time", True):  # pseudo-time: the march is an iteration
        n = s["scalars"]["convergence"]["field_updates"] if "convergence" in s["scalars"] else len(h)
        t, label = np.arange(1, len(h) + 1) * n / len(h), "field updates"
    else:
        t, label = np.cumsum(_series(h, "time")) * 1e3, "t (ms)"
    fig = _figure(10, 6, layout="constrained")
    ax = fig.subplots(2, 2)
    _curves(ax[0, 0], t, {"voltage": _series(h, "volts")}, "arc voltage", "V", label)
    _curves(ax[0, 1], t, {"peak": _series(h, "t_max", 1e-3)}, "peak gas temperature", "kK", label)
    _curves(ax[1, 0], t, {"component": _series(h, "u_max")}, "largest velocity component", "m/s", label)
    _curves(ax[1, 1], t, {"energy": np.abs(_series(h, "energy"))}, "energy balance residual", "share of Joule power", label, log=True)
    fig.suptitle(title, x=0.01, ha="left")
    fig.savefig(out / "history.png")


# ------------------------------------------------------------------------------------------------ movie
def _times(t, n):
    """Index pairs and weights that play the snapshot times t uniformly over n video frames."""
    now = np.linspace(t[0], t[-1], n)
    k = np.clip(np.searchsorted(t, now, "right") - 1, 0, len(t) - 2)
    return now, k, np.clip((now - t[k]) / np.maximum(t[k + 1] - t[k], 1e-30), 0, 1)


def _pixels(fig):
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def _movie(path, fig, frames, scale, panels, history_t, curves, clock, unit, fps=24):
    """Write the MP4 of `fig` through ffmpeg: in each frame the images of `panels` ((left, top, width, height) in pixels,
    function of the frame interpolator) replace their boxes, and the `curves` {title: values}, those that change, are
    drawn up to the time shown. `scale` turns snapshot times into the unit of `history_t`."""
    from matplotlib.ticker import MaxNLocator
    from PIL import Image, ImageDraw, ImageFont

    curves = {k: y for k, y in curves.items() if np.ptp(y) > 0.02 * np.abs(y).max()}
    axes, lines = [], []
    for k, (title, y) in enumerate(curves.items()):
        ax = _box(fig, 0.75 + k * 12.0 / max(len(curves), 1), 5.82, 12.0 / max(len(curves), 1) - 0.8, 0.9)
        lines.append(ax.plot(history_t, y, color=SERIES[k])[0])
        ax.set_title(title, fontsize=15)
        ax.set_xlim(history_t[0], history_t[-1])
        ax.tick_params(labelsize=15)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.grid(True, lw=0.5)
        axes.append(ax)
    for line in lines:
        line.set_alpha(0.25)
    base = _pixels(fig)
    for line in lines:
        line.set_alpha(1.0)
    bright = _pixels(fig)
    boxes = [ax.get_window_extent() for ax in axes]
    H, W = base.shape[:2]
    font = ImageFont.truetype(__import__("matplotlib").font_manager.findfont("DejaVu Sans"), 30)
    now, k, w = _times(frames["t"] * scale, 192)
    part = path.with_name("movie.part.mp4")  # renamed when the encoding is complete
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
                          "-c:v", "libx264", "-preset", "veryfast", "-crf", "25", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)], stdin=subprocess.PIPE)
    try:
        for i, t in enumerate(now):
            mix = lambda key: (1 - w[i]) * frames[key][k[i]] + w[i] * frames[key][k[i] + 1]
            frame = base.copy()
            for b in boxes:
                x0, y0, x1, y1 = int(b.x0), int(H - b.y1) - 2, int(b.x1) + 1, int(H - b.y0)
                x = int(np.clip(x0 + (t - history_t[0]) / max(history_t[-1] - history_t[0], 1e-30) * b.width, x0, x1))
                frame[y0:y1, x0:x] = bright[y0:y1, x0:x]
                frame[y0:y1, max(x - 1, x0):x + 1] = (244, 241, 250)
            for (left, top, pw, ph), image in panels:
                frame[top:top + ph, left:left + pw] = np.clip(image(mix), 0, 255)
            label = Image.new("RGB", (240, 42), NIGHT)
            ImageDraw.Draw(label).text((4, 2), f"t = {t:{clock}} {unit}", font=font, fill=INK)
            frame[8:50, W - 260:W - 20] = np.asarray(label)
            p.stdin.write(frame.tobytes())
        p.stdin.close()
        if p.wait():
            raise RuntimeError("ffmpeg failed")
        part.replace(path)
    finally:  # whatever went wrong: no child and no half movie stays
        with suppress(OSError):
            p.stdin.close()
        p.wait()
        part.unlink(missing_ok=True)


def pool_movie(out, s, d, frames, title):
    v = _pool_view(s, d, frames["f"], frames["f_top"])
    aspect = 2 * v["half"] / (v["H"] - v["z0"])
    fig = _figure(12.8, 7.2, dpi=100)
    fig.suptitle(title, x=0.01, ha="left", fontsize=20)
    rng = _T_range(frames["T"][:, v["row"]], frames["f"][:, v["row"]])
    speed = np.percentile(np.hypot(frames["U"][:, 0], frames["U"][:, 1]), 99.5) * 1e3 or 1.0
    panels = []
    for surface in (False, True)[:1 + v["top"]]:
        left, pw, ph = (80, 660, int(660 / aspect)) if not surface else (850, 310, 310)
        if not surface and ph > 340:
            pw, ph = int(340 * aspect), 340
        r, disc = _panel(v, surface, pw, ph)
        ax = _box(fig, left / 100, 1.05, pw / 100, ph / 100)
        ax.set(xlim=r.lim[:2], ylim=r.lim[2:], title="top cells" if surface else "section y = 0", xlabel="x (mm)", ylabel="y (mm)" if surface else "height (mm)")
        ax.tick_params(labelsize=15)
        if not surface and not v["z0"]:  # the copper hearth with its cooling channels, below the button
            depth = 40 * v["H"] / ph
            hearth = _box(fig, left / 100, 1.05 + ph / 100, pw / 100, 0.4)
            hearth.set_facecolor(COPPER)
            hearth.plot(np.linspace(0.1, 0.9, 6), np.full(6, 0.5), "o", ms=13, color=NIGHT)
            hearth.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
            ax.tick_params(pad=2)
            ax.set_xlabel("")  # the hearth sits where the label would
            ax.spines["bottom"].set_position(("data", -depth))
        tracers = Tracers(r, speed, 700 if surface else 900, seed=1 + surface)

        def image(mix, surface=surface, r=r, disc=disc, tracers=tracers):
            T, f, U = (mix(q) for q in (("T_top", "f_top", "U_top") if surface else ("T", "f", "U")))
            img, liquid = _image(r, disc, T, f, rng)
            tracers.step(1e3 * U, (f > 0.5) & (v["metal"] if surface else v["row"][:, None]))
            tracers.draw(img, (liquid > 0.55).astype(np.float32))
            return img
        panels.append(((left, 105, pw, ph), image))
    for k, (stops, label, lo, hi) in enumerate(_bars(v, frames["f"], frames["f_top"], rng)):
        _bar(fig, (11.85, 0.9 + 2.2 * k, 0.14, 1.8), _ramp(stops), label, lo, hi, size=13)
    h = s["history"]
    curves = {"melted (%)": _series(h, "melt_fraction", 100), "surface, hottest (K)": _series(h, "T_surf_max")}
    if _series(h, "P_hearth").max() > 0.01 * _series(h, "P_arc").max():
        curves["heat into the hearth (kW)"] = _series(h, "P_hearth", 1e-3)
    _movie(out / "movie.mp4", fig, frames, 1.0, panels, _series(h, "t"), curves, ".2f", "s")


def arc_movie(out, s, m, frames, title):
    v = _arc_view(s, m)
    fig = _figure(12.8, 7.2, dpi=100)
    fig.suptitle(title, x=0.01, ha="left", fontsize=20)
    pw, ph = 930, int(930 * v["top"] / (2 * v["reach"]))
    if ph > 400:
        pw, ph = int(400 * 2 * v["reach"] / v["top"]), 400
    sec = _plane(v, pw, ph)
    ax = _box(fig, 0.8, 0.95, pw / 100, ph / 100)
    ax.set(xlim=sec.lim[:2], ylim=sec.lim[2:], title="electrode plane", xlabel=v["xlabel"], ylabel="height (mm)")
    ax.tick_params(labelsize=15)
    top = _floor(v, 210)
    ax2 = _box(fig, 10.45, 0.95, 2.1, 2.1)
    ax2.set(title="just above the anode", xlim=top.lim[:2], ylim=top.lim[2:], xticks=[], yticks=[])
    ax2.set_xlabel(f"{2 * top.lim[1]:.0f} mm square")
    Tmax = max(float(np.percentile(frames["T"], 99.8)), 2e4)
    _bar(fig, (10.6, 3.65, 0.14, 1.35), _ramp(ARGON), "temperature (kK)", 0.3, Tmax / 1e3, size=13)
    rod = _cover(v["rods"], sec)
    grown = v["grown"](grow=3.2 * v["reach"] / pw)
    edge = np.clip(_cover(grown, sec) - rod, 0, 1)
    tracers = Tracers(sec, np.percentile(np.hypot(frames["U"][:, 0], frames["U"][:, 1]), 99.5) * 1e3, 1100, life=30)

    def plane(mix):
        T = mix("T")
        img = gas_image(sec(T), Tmax)
        tracers.step(1e3 * mix("U"), ~v["solid"] & (T > 3000))
        tracers.draw(img, 1 - rod)
        return _blend(_blend(img, ROD_EDGE, edge), ROD, rod)
    panels = [((80, 95, pw, ph), plane), ((1045, 95, 210, 210), lambda mix: gas_image(top(mix("T_top")), Tmax))]
    h = s["history"]
    _movie(out / "movie.mp4", fig, frames, 1e3, panels, np.cumsum(_series(h, "time")) * 1e3,
           {"arc voltage (V)": _series(h, "volts"), "peak gas temperature (kK)": _series(h, "t_max", 1e-3)}, ".3f", "ms")


# ------------------------------------------------------------------------------------------------ the whole folder
class _Arrays(dict):
    """The arrays of an npz file, each read when it is first used; empty without the file."""

    def __init__(self, path):
        super().__init__()
        self.file = np.load(path) if path.exists() else {}

    def __missing__(self, key):
        self[key] = self.file[key]
        return self[key]

    def __contains__(self, key):
        return key in self.file

    def __bool__(self):
        return any(True for _ in self.file)


def draw(out):
    """Write the figures, and with ``frames.npz`` and ffmpeg the movie, of the result folder `out`; returns their paths."""
    import matplotlib

    out = Path(out)
    s = json.loads((out / "summary.json").read_text())
    d, m, frames = (_Arrays(out / f"{n}.npz") for n in ("fields", "maps", "frames"))
    kind = "arc" if "scalars" in s else "pool" if "final" in s else "coupled"
    title = s.get("case", out.resolve().name).replace("_", " ")
    title = title[:1].upper() + title[1:]
    grid = kind == "arc" or "metal" in d
    if not grid:
        print(f"no section{' or arc' if kind == 'coupled' else ''} figures, melt size or movie: the folder holds no grid (a run with --no-plots, or from Python without frames)")
    elif not frames and kind == "arc" and not s["scalars"].get("config", {}).get("local_time", True):
        print("no movie: the folder holds no frames (a run with --no-plots)")
    elif frames and not shutil.which("ffmpeg"):
        print("no movie: ffmpeg not found")
    movie = grid and bool(frames) and bool(shutil.which("ffmpeg"))
    names = []

    def encode(make, *args):
        try:
            make(out, s, *args, frames, title)
            names.append("movie.mp4")
        except (OSError, RuntimeError):  # ffmpeg without libx264, or one that stops: the figures stand
            print("no movie: ffmpeg failed")
    with matplotlib.rc_context(STYLE):
        if kind == "arc":
            if m:  # a diverged run has its history only
                arc_figures(out, s, m, title), anode_figure(out, s, m, title)
                names += ["fields.png", "anode.png"]
            if s["history"]:
                arc_history(out, s, title)
                names.append("history.png")
            if m and movie:
                encode(arc_movie, m)
        else:
            if grid:
                pool_figures(out, s, d, title)
                names.append("section.png")
            pool_history(out, s, d, frames, title)
            names.append("history.png")
            if kind == "coupled" and m:
                arc_figures(out, s, m, title, "arc.png"), anode_figure(out, s, m, title)
                names += ["arc.png", "anode.png"]
            if movie:
                encode(pool_movie, d)
    return [out / n for n in names]
