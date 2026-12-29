"""Two-way coupling of the arc (:mod:`meltax.arc`) and the melt pool (:mod:`meltax.pool`), quasi-steady.

The arc settles in milliseconds, the pool in seconds, so the two are exchanged at intervals: the arc is advanced at a
fixed anode temperature and its anode maps averaged over a few samples; the pool is advanced by ``exchange_every``
seconds under those maps; the pool's top-face temperature becomes the arc's next anode temperature (under-relaxed by
``relax``). This assumes time-scale separation: the arc is in equilibrium with the anode at every exchange.

Exchanged, arc to pool: anode current density (it also sets J and B in the metal), total anode heat flux (electron
condensation and enthalpy, gas conduction, and the optically thin radiation of the column), gas shear and pressure
(the pressure loads a free surface if the pool has one). Pool to arc: the top-face temperature, the plate or hearth
outside the metal at ``t_outside``. Not exchanged: metal vapour (the arc stays pure argon), the free-surface shape
(the arc's anode is the flat plane z = 0), and heat the arc deposits outside the metal (reported, not applied).

Both maps go through a conservative remap (cell overlap areas), so the integrals of current, heat and force, and the
area mean of the temperature, are carried exactly between the two grids where they overlap.
"""
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import arc as A
from . import plots
from . import pool as P
from .metal import boiling_point


def overlap(a, b):
    """Overlap lengths of the cells with edges b (rows) and the cells with edges a (columns)."""
    a, b = np.asarray(a), np.asarray(b)
    return np.maximum(np.minimum(b[1:, None], a[None, 1:]) - np.maximum(b[:-1, None], a[None, :-1]), 0.0)


def pool_edges(g):
    """Cell edges of the pool's top in x and y."""
    dx, dy = g["d"][0], g["d"][1]
    y = np.unique(g["Y"][0, :, 0])
    return g["x"][0] - dx / 2 + dx * np.arange(len(g["x"]) + 1), y[0] - dy / 2 + dy * np.arange(len(y) + 1)


class Exchange:
    """Overlap matrices between the arc's anode cells and the pool's top cells (the axes of both meet at x = y = 0)."""

    def __init__(self, cfg, pool):
        ex, ey = pool_edges(pool.g)
        self.wx, self.wy = jnp.asarray(overlap(cfg.edges[0], ex)), jnp.asarray(overlap(cfg.edges[1], ey))
        self.arc_area = jnp.asarray(np.outer(np.diff(cfg.edges[0]), np.diff(cfg.edges[1])))
        self.pool_area = pool.g["d"][0] * pool.g["d"][1]
        self.x, self.y = pool.g["x"], np.unique(pool.g["Y"][0, :, 0])
        self.metal = jnp.asarray(pool.g["metal"][..., -1], float)

    def to_pool(self, m):
        """Arc anode maps (densities per unit area on the arc cells) as the same densities on the pool's top cells, in the
        layout of an arc maps file (``pool.anode_maps`` reads it)."""
        put = lambda a: self.wx @ a @ self.wy.T / self.pool_area
        return dict(x=self.x, y=self.y, anode_jz=put(m["jz"]), anode_q_arc=put(m["q"]), anode_pressure=put(m["pressure"]),
                    anode_shear=jnp.stack([put(m["shear"][i]) for i in (0, 1)]))

    def to_arc(self, Ts, t_outside):
        """Top-face temperature of the pool (metal cells; ``t_outside`` elsewhere and beyond the pool) as the area mean
        on each arc anode cell, shape (nx, ny, 1)."""
        T = jnp.where(self.metal > 0, Ts, t_outside)
        covered = self.wx.T @ jnp.ones_like(T) @ self.wy
        return ((self.wx.T @ T @ self.wy + t_outside * (self.arc_area - covered)) / self.arc_area)[..., None]


@A._placed
def arc_maps(cfg, geo, s):
    """Anode maps of an arc state in JAX: current density leaving the anode jz (A/m^2), total heat flux q (W/m^2, as in
    ``arc.diagnostics``: electron, conduction and the view factor of the optically thin column, here from every gas cell),
    gas shear (2, nx, ny) and pressure (Pa) on the first cell."""
    w, g = A.widths(cfg), geo["gasmask"]
    em, pr = A.fields(cfg, geo, s.T, s.phi), geo["gas"](s.T)
    jz, T0 = em["Jf"][2][:, :, 0], s.T[:, :, 0]
    q = jnp.abs(jz) * (cfg.work_function + cfg.electron_enthalpy * 2.5 * A.KB * T0 / A.QE) + 2 * A._wall_mean(geo, pr, s.T)[:, :, 0] * (T0 - geo["anode_T"][:, :, 0]) / w[2][0]
    power = 4 * jnp.pi * cfg.radiation_scale * pr["nec"] * g * A._volume(w)  # W per cell
    x, y, zc = (0.5 * (np.asarray(e[1:]) + np.asarray(e[:-1])) for e in cfg.edges)
    X, Y = np.meshgrid(x, y, indexing="ij")
    dx2 = (X[:, :, None, None] - X[None, None]) ** 2 + (Y[:, :, None, None] - Y[None, None]) ** 2

    def layer(k):  # flux on every anode cell from the emitting cells of one layer
        z = jnp.asarray(zc)[k]
        return jnp.einsum("ab,abij->ij", power[:, :, k], z / (4 * jnp.pi * (dx2 + z**2) ** 1.5))
    q = q + jnp.sum(jax.lax.map(layer, jnp.arange(len(zc))), 0)
    shear = jnp.stack([2 * pr["mu"][:, :, 0] * s.u[i][:, :, 0] / w[2][0] for i in range(2)])
    return A._whole(cfg, dict(jz=jz, q=q, shear=shear, pressure=s.p[:, :, 0], volts=em["volts"]))


_arc_maps = A._jit(arc_maps, static_argnums=0)


def loads(pool, maps):
    """Pool surface loads from maps on its top cells (the dict of ``Exchange.to_pool``): the arrays ``Pool`` takes from an
    arc maps file, without the interpolation (same values on the same cells), with J and B per electrode."""
    m, el = pool.metal[..., -1], pool.el
    xy = np.stack([pool.g["X"][..., 0], pool.g["Y"][..., 0]], -1)
    near = np.argmax(xy @ el["foot"][:, :2].T, -1) if len(el["foot"]) > 1 else np.zeros(xy.shape[:2], int)
    q = maps["anode_q_arc"] * m
    spots = [maps["anode_jz"] * m * (near == k) for k in range(len(el["foot"]))]
    qb = jnp.stack([q] + [0 * q] * (len(spots) - 1))[None]
    Jb, Bb = (a[None] for a in P.em_on(pool.g, pool.gu, el, pool.v["sigma_j"], pool.v["sigma_e"], spots=spots))
    return dict(qb=qb, spots=spots, Jb=Jb, Bb=Bb, tau=maps["anode_shear"] * m, pressure=maps["anode_pressure"] * m)


@contextmanager
def _loaded(pool, ld):
    """The pool with the given loads in place of its own (restored on exit); used inside the traces below so that one
    compilation serves every exchange."""
    keep = {k: getattr(pool, k) for k in ("qb", "Jb", "Bb", "currents", "tau", "period", "load")}
    n = len(pool.el["foot"])
    pool.qb, pool.Jb, pool.Bb, pool.period = ld["qb"], ld["Jb"], ld["Bb"], None
    pool.currents, pool.tau = (lambda t: jnp.ones(n)), (lambda t: ld["tau"])
    if pool.load is not None:
        pool.load = lambda t: ld["pressure"]
    try:
        yield pool
    finally:
        for k, v in keep.items():
            setattr(pool, k, v)


@partial(jax.jit, static_argnums=(0, 3))
def _march(pool, s, ld, steps, end):
    with _loaded(pool, ld):
        return P.Pool.march.__wrapped__(pool, s, steps, end)


@partial(jax.jit, static_argnums=0)
def _diagnose(pool, s, ld):
    with _loaded(pool, ld):
        T, f = pool.thermo(s["h"], s["c"])
        return dict(P.Pool._diagnose.__wrapped__(pool, s), Ts=pool.surface(T, pool.conductivity(T, f, s["U"]), s["t"], par=s.get("par"), c=s["c"])[0])


def advance_pool(pool, s, ld, end, chunk=200, watch=None):
    """March the pool to time ``end`` under the loads ``ld``."""
    while float(s["t"]) < end - 1e-9:
        s = _march(pool, s, ld, chunk, jnp.asarray(end, float))
        if not np.isfinite(float(jnp.sum(s["h"]))):
            raise FloatingPointError(f"pool state non-finite before t = {end} s")
        if watch:
            watch(s)
    return s


@A._placed
def exchange(cfg, geo, ex, pool, a, s, end, steps, arc_updates=100, samples=4, t_outside=None):
    """One exchange of ``run`` (with ``relax=1``) as a pure function, for derivatives through the arc, the anode maps, the
    current and the field in the metal, and the pool: the arc under ``geo["anode_T"]``, then the pool to time ``end`` in at
    most ``steps`` time steps; if they do not reach ``end``, the pool state is NaN. ``cfg`` and ``geo`` may come from
    ``arc.with_par``, and ``s`` may carry the pool's ``par``. Returns the arc state, the pool state and the next anode
    temperature of the arc, for ``dict(geo, anode_T=...)``, with ``t_outside`` (default ``cfg.t_anode``) outside the metal.

    The derivative is that of this many arc updates from this arc state, not of an arc settled under the anode."""
    t_outside = cfg.t_anode if t_outside is None else t_outside
    blocks = lambda a, n: jax.lax.scan(lambda a, _: (jax.checkpoint(lambda a: A.block(cfg, geo, a))(a), None), a, None, length=n)[0]

    def sample(a, _):
        a = blocks(a, max(1, arc_updates // samples))
        return a, arc_maps(cfg, geo, a)
    a, m = jax.lax.scan(sample, blocks(a, arc_updates), None, length=samples)
    ld = loads(pool, ex.to_pool(jax.tree.map(lambda x: jnp.mean(x, 0), m)))
    s = _march.__wrapped__(pool, s, ld, steps, end)
    s = jax.tree.map(lambda x: jnp.where(s["t"] >= end - 1e-9, x, jnp.nan), s)
    return a, s, ex.to_arc(_diagnose.__wrapped__(pool, s, ld)["Ts"], t_outside)


def run(arc_cfg, pool, t_end, exchange_every, arc_updates=100, samples=4, relax=1.0, T0=300.0, t_outside=None,
        arc_state=None, pool_state=None, log=print, watch=None):
    """Coupled march to ``t_end`` seconds of pool time with an exchange every ``exchange_every`` seconds.

    At each exchange the arc gets ``arc_updates`` field updates (``arc.advance``) at the current anode temperature, then
    ``samples`` more blocks of ``arc_updates // samples`` whose anode maps are averaged. ``t_outside`` (default
    ``arc_cfg.t_anode``) is the anode temperature outside the metal. ``pool.el`` must hold the same electrodes as the arc.
    ``watch(s)`` is called with the pool state after every chunk of steps.
    Returns the arc state, its geometry (with the last anode temperature), the pool state and the history of exchanges."""
    ex, geo = Exchange(arc_cfg, pool), A.setup(arc_cfg)
    t_out = arc_cfg.t_anode if t_outside is None else t_outside
    a = A.initial(geo) if arc_state is None else arc_state
    s = pool.init(T0) if pool_state is None else pool_state
    zero = jnp.zeros(ex.metal.shape)
    ld = loads(pool, dict(anode_q_arc=zero, anode_jz=zero, anode_shear=jnp.stack([zero, zero]), anode_pressure=zero))
    history, first = [], True
    while True:
        d = _diagnose(pool, s, ld)
        new = ex.to_arc(d["Ts"], t_out)
        geo["anode_T"] = new if first else relax * new + (1 - relax) * geo["anode_T"]
        if float(s["t"]) >= t_end - 1e-9:
            break
        a, mon = A.advance(arc_cfg, geo, a, arc_updates)
        acc = []
        for _ in range(samples):
            a, mon = A.advance(arc_cfg, geo, a, max(1, arc_updates // samples))
            acc.append(_arc_maps(arc_cfg, geo, a))
        m = {k: sum(x[k] for x in acc) / len(acc) for k in acc[0]}
        if arc_cfg.devices > 1:  # the pool runs on one device
            m = jax.device_put(m, jax.devices()[0])
        ld = loads(pool, ex.to_pool(m))
        s = advance_pool(pool, s, ld, float(s["t"]) + exchange_every, watch=watch)
        row = dict(t=float(s["t"]), volts=float(m["volts"]), current_arc=float(jnp.sum(m["jz"] * ex.arc_area)),
                   heat_arc=float(jnp.sum(m["q"] * ex.arc_area)), heat_metal=float(jnp.sum(ld["qb"]) * ex.pool_area),
                   anode_T_max=float(jnp.max(geo["anode_T"])), t_max_arc=float(mon["t_max"]),
                   **{k: float(v) for k, v in _diagnose(pool, s, ld).items() if k not in ("Ts", "t")})
        history.append(row)
        if log:
            log(" ".join(f"{k}={v:.5g}" for k, v in row.items()), flush=True)
        first = False
    return a, geo, s, history


def run_case(systems, out, frames=None, case=None, **kw):
    """``run`` for the command line: writes summary.json, fields.npz (pool fields, arc temperature and the anode
    temperature it sees), with `frames` (the run will be drawn), the pool snapshots and maps.npz (the final arc: anode maps and
    planes)."""
    from .cli import _save, anode_planes, grid_arrays
    arc_cfg, pool = systems
    watch = None if frames is None else lambda s: frames(lambda: plots.pool_frame(pool, s))
    a, geo, s, history = run(arc_cfg, pool, watch=watch, **kw)
    T, f = pool.thermo(s["h"], s["c"])
    summary = dict(R=pool.g["R"], H=pool.g["H"], history=history,
                   arc={k: getattr(arc_cfg, k) for k in ("tips", "axes", "rod_radius", "tip_radius", "cone_half_angle", "local_time")})
    if pool.film is not None and not pool.alloy:
        summary["T_boil"] = boiling_point(species=pool.v.get("vapour"))
    fields = dict(T=T, f=f, x=pool.g["x"], z=pool.g["z"], anode_T=geo["anode_T"][..., 0], T_arc=a.T)
    drawn = {}
    if frames is not None:  # what only the figures need
        fields.update(U=s["U"], c=s["c"], **grid_arrays(pool))
        drawn["maps"] = anode_planes(arc_cfg, A.diagnostics(arc_cfg, geo, a)[0])
    _save(Path(out), summary, case, fields=fields, **drawn)
    if frames is not None:
        frames.save(out)
    return a, geo, s, history
