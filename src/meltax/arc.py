"""Steady LTE magnetohydrodynamic model of one or several argon arcs on a graded Cartesian grid.

Unknowns are the temperature T, the velocity u, the pressure p and the electric potential phi of a gas in
local thermodynamic equilibrium, with properties tabulated against T (meltax.properties):

    div(rho u) = 0
    div(rho u u) = -grad p + div(tau) + J x B + (rho - rho_ambient) g
    div(rho u h) = div(k grad T) + J.E - 4 pi eps_N + (5 k_B / 2 e) J.grad T
    div(sigma grad phi) = S,   J = -sigma grad phi,   B = curl A + B_rods,   -lap A = mu_0 J

The anode is the plane z = 0 (phi = 0, fixed temperature, no slip); the other faces are open. Cathodes are
solid cones on rods of any tilt, at a fixed temperature unless `cathode="thermionic"`. Where the current leaves
the gas is set by `Arc.cathode`:

"plane"       the boundary condition of Hsu, Etemadi and Pfender (J. Appl. Phys. 54, 1293, 1983): the axial density
              j_max exp(-b r) on the plane through the tip normal to the rod, out to a cutoff radius; the gas above
              that plane carries no current.
"cone"        the same density per unit area normal to the rod, on the faces of the cone.
"surface"     the same density per unit area of the cone.
"thermionic"  the rods conduct current and heat and emit thermionically (see cathode_surface).

For "cone" and "surface" the current also crosses the half cell next to the cathode at the cell's conductivity.
For the prescribed options the current is closed through each rod above the tip plane with the plane's profile; A takes
Biot-Savart values on the side and top faces and is mirrored in the anode (each arc's current continues straight down,
which for one axisymmetric arc gives the exact field above the anode); the rods beyond the domain are filaments, and
`b_uniform` adds an external field (an asymmetric return lead). The steady state is reached by pseudo-time marching:
explicit second-order upwind fluxes, a pressure projection of the face mass fluxes, and a local time step for the
temperature; a run stops when the monitors are steady and the energy balance closes.
"""
import inspect
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache, partial, wraps
from queue import SimpleQueue
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import brentq
from scipy.special import gammainc
from solvax import fast_diagonal, flux_form_operator, pcg
from solvax.pcg import CONVERGED, NON_POSITIVE_CURVATURE, NONFINITE, PRECONDITIONER_BREAKDOWN

from . import sheath
from .properties import load

jax.config.update("jax_enable_x64", True)

MU0, KB, QE, STEFAN = 4e-7 * np.pi, 1.380649e-23, 1.602176634e-19, 5.670374419e-8
BIG = 1e12  # stands for the conductivity or viscosity of a wall
# for split solves: the default inner product of pcg ravels its vectors, which gathers an uneven split (SOLVAX >= 0.40)
SPLIT_DOT = {"inner_product": lambda u, v: jnp.sum(u * v)} if "inner_product" in inspect.signature(pcg).parameters else {}
FACES = ((0, 0), (0, -1), (1, 0), (1, -1), (2, -1))  # outer faces where A takes Biot-Savart values (the anode is z = 0)
PHI_ENDS = (("neumann", "neumann"), ("neumann", "neumann"), ("dirichlet", "neumann"))  # potential: grounded anode
P_ENDS = (("dirichlet", "dirichlet"), ("dirichlet", "dirichlet"), ("neumann", "dirichlet"))  # pressure: open faces


def graded(lo, hi, fine, core_lo, core_hi, coarse, ratio=1.15):
    """Cell edges from lo to hi: width `fine` inside [core_lo, core_hi], growing by `ratio` up to `coarse` outside."""
    if not (min(fine, coarse) > 0 and lo - 1e-12 <= core_lo and core_hi <= hi + 1e-12 and core_hi - core_lo >= 0.5 * fine):
        raise ValueError("graded: sizes must be positive and the fine region at least half a cell wide and inside the grid")
    def side(start, end):  # widths marching from the core to a boundary
        out, w = [], fine
        while abs(end - start) - sum(out) > 1e-12:
            w = min(w * ratio, coarse)
            out.append(min(w, abs(end - start) - sum(out)))
        if len(out) > 1 and out[-1] < 0.5 * out[-2]:  # merge a sliver into its neighbour
            out[-2:] = [out[-2] + out[-1]]
        return out
    n = max(1, round((core_hi - core_lo) / fine))
    widths = side(core_lo, lo)[::-1] + [(core_hi - core_lo) / n] * n + side(core_hi, hi)
    return tuple(float(v) for v in lo + np.concatenate([[0.0], np.cumsum(widths)]))


def uniform(shape, size):
    """Edges of a uniform grid of `shape` cells over `size` metres: x and y centred on 0, z from the anode."""
    return tuple(tuple(float(v) for v in np.linspace(-0.5 * L * (ax < 2), L * (0.5 if ax < 2 else 1.0), m + 1)) for ax, (m, L) in enumerate(zip(shape, size)))


def arc_grid(fine, half, core, top, tip, coarse=None, below=1.5e-3, above=0.8e-3, anode_cell=None, cathode_cell=None):
    """Edges refined to `fine` within `core` of the axis and from `below` to `above` the tip plane z = `tip`, growing to
    `coarse` (default 2.5 fine) out to `half` from the axis and up to `top` above the tips.
    `anode_cell` (at most `coarse`), `cathode_cell` (at most `fine`): height of the first cell on the anode and of the two
    cells that meet at the tip plane."""
    coarse, a, c = 2.5 * fine if coarse is None else coarse, anode_cell or 0.0, cathode_cell or 0.0
    if min(fine, coarse, tip, top) <= 0 or 0 in (anode_cell, cathode_cell) or not 0 <= a <= coarse or not 0 <= c <= min(fine, top) or a + c > tip:
        raise ValueError("arc_grid: sizes must be positive, anode_cell <= coarse, cathode_cell <= fine, and both fit under the tip")
    below, above = (fine * max(1, round(v / fine)) for v in (below, above))  # a cell face lies on the tip plane
    xy = graded(-half, half, fine, -core, core, coarse)
    if not (a or c) and tip > below - 1e-12 and top > above - 1e-12:
        return (xy, xy, graded(0.0, tip + top, fine, tip - below, tip + above, coarse))

    def size(z):  # each refined interval keeps its cell size, which grows by about 15 % per cell away from it
        near = ((0.0, a, a or coarse), (tip - below, tip + above, fine), (tip - c, tip + c, c or fine))
        return np.minimum(coarse, np.min([w + np.log(1.15) * np.maximum(0.0, np.maximum(lo - z, z - hi)) for lo, hi, w in near], axis=0))
    z = [0.0] + [a] * (a > 0)
    for lo, hi in ((a, tip - c), (tip + c, tip + top)):  # equal steps of the integral of dz / size
        if hi - lo > 1e-12:
            x = np.linspace(lo, hi, 2001)
            cells = np.concatenate([[0.0], np.cumsum(np.diff(x) / size(0.5 * (x[1:] + x[:-1])))])
            z += list(np.interp(np.linspace(0.0, cells[-1], max(1, round(cells[-1])) + 1)[1:], cells, x))
        z += [tip, tip + c] * (c > 0 and hi < tip)
    w = np.diff(z)
    if max(np.max(w[1:] / w[:-1]), np.max(w[:-1] / w[1:])) > 2 + 1e-9:
        raise ValueError("arc_grid: neighbouring cells would differ by more than a factor of 2; change anode_cell, cathode_cell or fine")
    return (xy, xy, tuple(float(v) for v in z))


def ring(n=4, radius=6e-3, gap=5e-3, tilt=35.0, phase=45.0):
    """Tips and axes of `n` cathodes `gap` above the anode, evenly spaced on a circle of `radius` from azimuth `phase`
    (degrees, counter-clockwise seen from above), each tilted outward by `tilt` degrees."""
    th, az = np.deg2rad(tilt), np.deg2rad(phase + 360.0 / n * np.arange(n))
    tips = tuple((float(radius * np.cos(a)), float(radius * np.sin(a)), gap) for a in az)
    return tips, tuple((float(np.sin(th) * np.cos(a)), float(np.sin(th) * np.sin(a)), float(np.cos(th))) for a in az)


@dataclass(frozen=True)
class Arc:
    edges: tuple = uniform((48, 48, 36), (0.024, 0.024, 0.018))  # cell edges along x, y, z in metres; see graded()
    tips: tuple = ((0.0, 0.0, 0.010),)  # cathode tip positions, m; the anode is z = 0
    axes: tuple = ((0.0, 0.0, 1.0),)  # unit vector from each tip along its rod
    currents: tuple = (200.0,)  # A per electrode
    rod_radius: float = 1.6e-3  # m
    cone_half_angle: float = 30.0  # degrees
    lead_length: float = 0.1  # m of rod carried as a filament
    j_max: float = 1.2e8  # A/m^2, cathode current density on the rod axis
    cathode: str = "plane"  # where the current leaves the gas: "plane", "cone", "surface" or "thermionic" (see setup)
    cutoff_radius: float = 3.0e-3  # m, outer radius of the current density on the tip plane (Hsu et al., Eq. 10)
    richardson: float = 5.0e4  # A m^-2 K^-2, emission constant of the cathode surface (thoriated tungsten, Lowke et al. 1997)
    cathode_work_function: float = 2.6  # V, effective
    emission_cooling: float = 0.0  # V, without `sheath`: work function that cools the cathode per emitted electron (4.52, tungsten: Tanaka et al. 2002, Eq. 10); 0: `cathode_work_function`
    ionisation_potential: float = 15.76  # V, energy an ion delivers to the cathode
    t_rod: float = 1000.0  # K, held over the last millimetre of each rod inside the domain, where the current leaves
    rod_length: float = 0.0  # m from the tip to the holder along the rod; above zero that last millimetre takes the temperature of the rod beyond the domain (rod_end) instead of t_rod
    t_holder: float = 300.0  # K, of the rod at its holder, for rod_length
    tip_radius: float = 0.0  # m, radius of the flat end of the cone
    t_cathode: float = 3000.0  # K
    t_anode: float = 1000.0  # K
    anode_field: str = ""  # npz with x, y (m) and T (K, shape (len(x), len(y))), e.g. a melt surface map from the pool model; t_anode beyond the map
    b_uniform: tuple = (0.0, 0.0, 0.0)  # T, a uniform external field, e.g. from an asymmetric return lead (arc blow)
    anode_profile: tuple = ()  # ((r, T), ...) in m and K: anode temperature against distance from the z axis, instead of t_anode
    t_ambient: float = 1000.0  # K, gas entering through the open faces
    sigma_floor: float = 1.0  # S/m, lower bound of the gas conductivity
    plane_face: float = 0.0  # 1: the "plane" current enters through the top face of the sink layer (Hsu's DA flux) in the cell-centred J
    work_function: float = 4.5  # V, anode
    gravity: float = 9.81  # m/s^2 along -z
    t_init: float = 12000.0  # K on the axis of the initial hot channel
    r_init: float = 1.0e-3  # m, radius of the initial hot channel
    cfl: float = 0.4
    opening: bool = True  # open faces: total pressure 0 on inflow, static 0 on outflow (False: static 0 everywhere)
    local_time: bool = True  # temperature marches with each cell's own stable step (False: capped by the flow step)
    upwind: int = 2  # convective fluxes: 2 van Leer, 3 minmod (second order), 1 first-order upwind (numerical-diffusion checks)
    dT_max: float = 200.0  # K, largest temperature change per pseudo-time step
    em_every: int = 25  # flow steps between updates of the potential and the magnetic field
    rtol: float = 1e-6  # of the pressure solve; the potential solve, scaled by its coefficient, stops at a third of it
    pcg_steps: int = 2000  # iteration cap of those solves
    single_preconditioner: bool = False  # apply their preconditioner in single precision (the iteration and all derivatives stay in double): for GPUs with slow double precision, at rtol near 1e-6
    devices: int = 1  # > 1: the updates of this one case run on that many of jax.devices(), in slabs along x (see sweep for one case per device); sensitivity() still runs on one; take other derivatives inside jax.jit
    radiation_scale: float = 1.0  # multiplies the net emission; other than 1 only in sensitivity studies
    electron_enthalpy: float = 1.0  # multiplies the electron enthalpy terms, in the gas and 2.5 k T / e at the anode (0: Lowke and Tanaka 2006)
    sheath: bool = False  # thermionic cathode: a near-cathode layer (meltax.sheath) carries current and heat across every tungsten face
    cathode_cooling: float = 4.5  # V, work function that cools the cathode per emitted electron when `sheath` (tungsten under the thoria)
    emit_above: float = 0.0  # K, with `sheath` a surface emits with `cathode_work_function` only above this, and as tungsten below (3323 K: molten thoria, Javidi Shirvan et al. 2016)
    emit_width: float = 50.0  # K, scale of the passage from the bare to the activated surface around `emit_above`
    bare: tuple = (4.5, 6.0e5)  # V and A m^-2 K^-2: work function and emission constant of the tungsten surface below `emit_above`
    sheath_floor: float = 3.0  # V, least layer voltage at which the layer's conductance is taken
    sheath_step: float = 4.0  # V, most the layer voltages move per field update (current-weighted rms): the potential linearised about next goes that far towards the solution
    cold_emission: float = 0.0  # thermionic cathode: 1, emitted electrons enter the gas at the surface temperature; 0, at the gas temperature (heated in the sheath, which is not resolved)
    gas: str = "argon_lte_1atm_menart"  # Menart and Malik net emission (lines and continuum); other tables in meltax/data

    @property
    def shape(self):
        return tuple(len(e) - 1 for e in self.edges)


class State(NamedTuple):
    T: jax.Array
    u: jax.Array  # (3, nx, ny, nz) cell velocities
    F: tuple  # face mass fluxes rho u, one array per axis
    p: jax.Array
    phi: jax.Array  # the potential the next field update starts from and, with a near-cathode layer, linearises about


@lru_cache(maxsize=8)
def widths(cfg):
    """Cell widths along each axis, as three NumPy vectors."""
    return tuple(np.diff(np.asarray(e)) for e in cfg.edges)


def _r(a, ax):
    return np.asarray(a).reshape([-1 if i == ax else 1 for i in range(3)])


def _wpad(w, ax, n=1):
    return _r(np.concatenate([[w[0]] * n, w, [w[-1]] * n]), ax)


def _volume(w):
    return _r(w[0], 0) * _r(w[1], 1) * _r(w[2], 2)


def _pad(q, ax, lo=None, hi=None, n=1):
    """Add n ghost cells at each end of axis ax: None copies the edge, "odd" negates it, a number is a value."""
    def ghost(v, i):
        e = jax.lax.slice_in_dim(q, i, i + 1, axis=ax) if i == 0 else jax.lax.slice_in_dim(q, q.shape[ax] - 1, q.shape[ax], axis=ax)
        g = e if v is None else -e if isinstance(v, str) else jnp.broadcast_to(jnp.asarray(v, e.dtype), e.shape)
        return jnp.repeat(g, n, axis=ax)
    if ax == 0:  # x is the split axis: XLA gathers a split array to concatenate along it, but not to pad it
        def pad(a, before, after):
            return jax.lax.pad(a, jnp.zeros((), a.dtype), [(before, after, 0)] + [(0, 0, 0)] * (a.ndim - 1))
        q = jnp.asarray(q)
        return pad(q, n, n) + pad(ghost(lo, 0), 0, q.shape[0] + n) + pad(ghost(hi, -1), q.shape[0] + n, 0)
    return jnp.concatenate([ghost(lo, 0), q, ghost(hi, -1)], axis=ax)


def _cut(q, ax, a, b):
    return jax.lax.slice_in_dim(jnp.asarray(q), a, q.shape[ax] + b if b <= 0 else b, axis=ax)


def _sharding(cfg, *axes):
    if not 1 <= cfg.devices <= len(jax.devices()):
        raise ValueError(f"devices = {cfg.devices}: {len(jax.devices())} available")
    return NamedSharding(Mesh(np.array(jax.devices()[: cfg.devices]), ("x",)), PartitionSpec(*axes))


def _hold(cfg, a, *axes):
    """Ask the compiler to keep `a` in slabs over cfg.devices, "x" in `axes` naming the split axis. Only a layout: no
    value changes, and outside a jitted function (or with one device) `a` is returned as it is."""
    if cfg.devices == 1 or not isinstance(a, jax.core.Tracer):
        return a
    return jax.lax.with_sharding_constraint(a, _sharding(cfg, *axes))


def _whole(cfg, tree):
    """Hand a split result back as whole arrays. What the compiler leaves on a mesh that cfg.devices does not divide
    cannot always be given to the next call (seen with 4 devices and 26 cells)."""
    return jax.tree.map(partial(_hold, cfg), tree)


def _place(cfg, tree):
    """Every concrete array of `tree` whole on each of cfg.devices. All inputs of a compiled split function must be so: with
    some placed and some not, XLA lays the others out itself, at times in a way that JAX cannot express."""
    if cfg.devices == 1:
        return tree
    put = lambda a: jax.device_put(a, _sharding(cfg)) if isinstance(a, (jax.Array, np.ndarray)) and not isinstance(a, jax.core.Tracer) else a
    return jax.tree.map(put, tree)


def _placed(f):
    """f(cfg, ...) with its inputs placed for cfg.devices, for use outside jit: a geometry with an anode temperature from the
    pool has that array on the pool's device, whoever put it there, and JAX refuses to mix it with a split state."""
    @wraps(f)
    def call(cfg, *args, **kwargs):
        args, kwargs = _place(cfg, (args, kwargs))
        return f(cfg, *args, **kwargs)
    return call


def _jit(f, static_argnums):
    """jax.jit of f(cfg, ...) with the inputs placed for cfg.devices."""
    compiled = jax.jit(f, static_argnums=static_argnums)

    def placed(cfg, args, kwargs):  # arguments given by name stay given by name
        args, kwargs = _place(cfg, (args, kwargs))
        return (cfg, *args), kwargs

    @wraps(f)
    def call(cfg, *args, **kwargs):
        a, k = placed(cfg, args, kwargs)
        return compiled(*a, **k)

    def lower(cfg, *args, **kwargs):
        a, k = placed(cfg, args, kwargs)
        return compiled.lower(*a, **k)
    call.lower, call.clear_cache = lower, compiled.clear_cache
    return call


def _split(cfg, tree):
    """Every cell and face array of `tree` in slabs along x."""
    def hold(a):
        if getattr(a, "ndim", 0) < 3 or any(a.shape[i - 3] - n not in (0, 1) for i, n in enumerate(cfg.shape)):
            return a
        return _hold(cfg, a, *(None,) * (a.ndim - 3), "x", None, None)
    return tree if cfg.devices == 1 else jax.tree.map(hold, tree)


@partial(jax.jit, static_argnums=0)  # jitted so that the slabs stay a layout when a caller runs outside jit
def _split_inverse(cfg, fd, r):
    """fd.solve(r) for r in x slabs: transforms along y and z on the slabs, an exchange to y slabs (all-to-all), the
    transforms along x, and back. fd.solve would sum partial transforms of the whole array over the devices instead."""
    def along(m, q, ax, constant=False):  # the matrix m applied along axis ax
        q = jnp.moveaxis(q, ax, 0)
        if constant:  # as solvax: on differences from the first slice, so that a uniform field stays exact
            q = jnp.concatenate([jnp.tensordot(m[:1], q, 1), jnp.tensordot(2 * m[1:, 1:], 0.5 * q[1:] - 0.5 * q[:1], 1)])
        else:
            q = jnp.tensordot(m, q, 1)
        return jnp.moveaxis(q, 0, ax)
    flat = getattr(fd, "constant_axes", ())
    modes = along(fd.inverse[2], along(fd.inverse[1], r, 1, 1 in flat), 2, 2 in flat)
    modes = along(fd.inverse[0], _hold(cfg, modes, None, "x", None), 0, 0 in flat) / _hold(cfg, fd.symbol(), None, "x", None)
    q = _hold(cfg, _hold(cfg, along(fd.basis[0], modes, 0), None, "x", None), "x", None, None)  # y slabs, then x: a second all-to-all
    return along(fd.basis[2], along(fd.basis[1], q, 1), 2)


def _inverse(cfg, fd):
    return fd.solve if cfg.devices == 1 else partial(_split_inverse, cfg, fd)


def _pick(q, flat):
    """q.ravel()[flat] without q.ravel() or an index along x: either gathers a split array on every device."""
    i, j, k = jnp.unravel_index(flat, q.shape)
    here = jnp.moveaxis(i[..., None] == jnp.arange(q.shape[0]), -1, 0)
    return jnp.sum(jnp.where(here, q[:, j, k], 0.0), 0)


def _argmax(q):
    """jnp.argmax(q) of a cell array, again without flattening all of it."""
    rows = q.reshape(q.shape[0], -1)
    i = jnp.argmax(rows.max(1))
    return i * rows.shape[1] + jnp.argmax(rows, 1)[i]


def _diffusion(q, k, w, z_wall, gas=None, potential=None, insulated=False, wall=None):
    """div(k grad q) with harmonic face coefficients; q = z_wall on the anode, zero gradient on open faces.

    `wall`: conductivity of the half cell on the anode in place of the cell's own (see :func:`_wall_mean`).

    With `gas` (1 in gas, 0 in solid) and `potential` (the integral of the gas conductivity up to each cell's q), the
    gas half cell of every solid face conducts with the mean conductivity between the two temperatures,
    (S2 - S1) / (T2 - T1) (Lowke, Morrow and Haidar 1997, Sec. 2.4); `insulated`: nothing crosses a solid face."""
    out = 0.0
    for ax in range(3):
        lo, klo = (z_wall, BIG) if ax == 2 else (None, None)
        qp, kp, wp = _pad(q, ax, lo), _pad(k, ax, klo), _wpad(w[ax], ax)
        res = wp / (2 * kp)  # half-cell resistances
        rl, rr = _cut(res, ax, 0, -1), _cut(res, ax, 1, 0)
        if gas is not None:
            gp, sp = _pad(gas, ax), _pad(potential, ax)
            gl, gr = _cut(gp, ax, 0, -1), _cut(gp, ax, 1, 0)
            dq, ds = jnp.diff(qp, axis=ax), jnp.diff(sp, axis=ax)
            apart = (jnp.abs(dq) > 1.0) & (ds != 0.0)  # ds = 0: both temperatures beyond one end of the table, where k is the end value
            mean = jnp.where(apart, ds / jnp.where(apart, dq, 1.0), jnp.where(gl > 0, _cut(kp, ax, 0, -1), _cut(kp, ax, 1, 0)))
            face = gl + gr == 1.0
            mean = jnp.where(face, mean, 1.0)  # elsewhere unused, and zero on the domain's faces: 1 / mean would give reverse mode 0 times infinity
            rl = jnp.where(face & (gl > 0), _cut(wp, ax, 0, -1) / (2 * mean), rl)
            rr = jnp.where(face & (gr > 0), _cut(wp, ax, 1, 0) / (2 * mean), rr) + BIG * (face & insulated)
        if ax == 2 and wall is not None:
            rr = rr.at[:, :, :1].set(_cut(wp, ax, 1, 2) / (2 * wall))
        out = out + jnp.diff(jnp.diff(qp, axis=ax) / (rl + rr), axis=ax) / _r(w[ax], ax)
    return out


def _wall_mean(geo, pr, T):
    """Mean gas conductivity between the anode and the first cell, (S - S_wall) / (T - T_wall) with S the integral of k:
    the half cell then carries the flux of steady conduction exactly, where the cell's own k overstates it under a hot arc."""
    t0, tw = T[:, :, :1], geo["anode_T"]
    dq, ds = t0 - tw, pr["kint"][:, :, :1] - geo["gas"](tw)["kint"]
    apart = (jnp.abs(dq) > 1.0) & (ds != 0.0)
    return jnp.where(apart, ds / jnp.where(apart, dq, 1.0), pr["k"][:, :, :1])


def _upwind(q, flux, w, ax, lo=None, hi=None, order=2):
    """Second-order (van Leer limited) upwind value of q on the n + 1 faces of axis ax; order=1: first-order upwind;
    order=3: second order with the minmod limiter."""
    qp, wp, n = _pad(q, ax, lo, hi, 2), _wpad(w[ax], ax, 2), q.shape[ax]
    grad = jnp.diff(qp, axis=ax) / (0.5 * (_cut(wp, ax, 0, -1) + _cut(wp, ax, 1, 0)))
    gm, g0, gp = (_cut(grad, ax, i, i + n + 1) for i in range(3))

    def slope(a, b):  # order 3: the minmod limiter (Roe 1986; Sweby, SIAM J. Numer. Anal. 21, 995, 1984), more diffusive
        if order == 3:
            return jnp.where(a * b > 0, jnp.sign(a) * jnp.minimum(jnp.abs(a), jnp.abs(b)), 0.0)
        return jnp.where(a * b > 0, 2 * a * b / jnp.where(a * b > 0, a + b, 1.0), 0.0) * (order > 1)
    ql, qr = _cut(qp, ax, 1, n + 2), _cut(qp, ax, 2, n + 3)
    left = ql + 0.5 * _cut(wp, ax, 1, n + 2) * slope(gm, g0)
    right = qr - 0.5 * _cut(wp, ax, 2, n + 3) * slope(gp, g0)
    return jnp.clip(jnp.where(flux > 0, left, right), jnp.minimum(ql, qr), jnp.maximum(ql, qr))


def _advection(q, F, w, ghost=None, order=2):
    """div(F q) - q div(F): rho u.grad(q) for a solenoidal mass flux F."""
    return sum((jnp.diff(F[ax] * _upwind(q, F[ax], w, ax, None if ax == 2 else ghost, ghost, order), axis=ax)
                - q * jnp.diff(F[ax], axis=ax)) / _r(w[ax], ax) for ax in range(3))


def _divergence(F, w):
    return sum(jnp.diff(F[ax], axis=ax) / _r(w[ax], ax) for ax in range(3))


def _jump(x, ax):
    """Difference across the n + 1 faces of axis ax, with x = 0 outside."""
    return jnp.diff(_pad(x, ax, 0.0, 0.0), axis=ax)


def _opening(F, rho, g):
    """Pressure on the open faces (ends of P_ENDS that are Dirichlet), from the mass flux F through each face (lagged one
    step): static pressure 0 where gas leaves, total pressure 0 (static -m^2 / (2 rho), m the inward mass flux per area)
    where it enters. The inflow test and the normal speed come from the face flux, as in OpenFOAM's totalPressure
    condition, so each face of an edge or corner cell is judged on its own.
    Returns {(axis, end): face array}."""
    out = {}
    for ax, ends in enumerate(P_ENDS):
        for end, kind in zip((0, -1), ends):
            if kind == "dirichlet":
                i = 0 if end == 0 else rho.shape[ax] - 1
                m = jax.lax.index_in_dim(F[ax], 0 if end == 0 else F[ax].shape[ax] - 1, ax, keepdims=False) * (1.0 if end == 0 else -1.0)
                cell = lambda q: jax.lax.index_in_dim(q, i, ax, keepdims=False)
                out[(ax, end)] = -0.5 * jnp.maximum(m, 0.0) ** 2 / cell(rho) * cell(g)
    return out


def _face_flux(op, values):
    """Extra conductance flux of the Dirichlet face values `values` (x = value instead of 0 on those faces)."""
    out = []
    for ax, c in enumerate(op.conductances()):
        b = jnp.zeros_like(c)
        for end in (0, -1):
            if (ax, end) in values:
                idx = [slice(None)] * 3
                idx[ax] = end
                b = b.at[tuple(idx)].set(2.0 * (-1.0 if end == 0 else 1.0) * c[tuple(idx)] * values[(ax, end)])
        out.append(b)
    return tuple(out)


def _gradient_flux(conductances, ends, x):
    """Conductance times the jump of x on every face of each axis (zero on Neumann ends, x = 0 on Dirichlet ends)."""
    out = []
    for ax, c in enumerate(conductances):
        e = np.ones(c.shape[ax])
        e[0], e[-1] = (2.0 * (kind == "dirichlet") for kind in ends[ax])  # the wall is half a cell away
        out.append(c * _jump(x, ax) * _r(e, ax))
    return tuple(out)


def _elliptic(op, laplacian, coefficient, rhs, x0, cfg, volume, scaled, faces=None):
    """Solve -div(coefficient grad x) = rhs / volume by conjugate gradients, for the boundary kinds of `op`.

    Returns the face conductances, x, the iteration count and the PCG status; `faces` maps the harmonic conductances to the ones used.

    The preconditioner is the constant-coefficient inverse `laplacian`, for a varying coefficient (`scaled`) between
    two scalings by coefficient^(-0.45). Concus and Golub (SIAM J. Numer. Anal. 10, 1103, 1973) take -1/2 for a smooth
    coefficient; across the steep edge of an arc and at tungsten, -0.45 needs fewer iterations (empirical)."""
    op, s = op.with_coefficients(conductivity=coefficient), coefficient**-0.45 if scaled else 1.0
    c = op.conductances() if faces is None else faces(op.conductances())
    inverse = _inverse(cfg, laplacian)
    if cfg.single_preconditioner:
        single = jax.tree.map(lambda a: a.astype(jnp.float32), laplacian)
        def inverse(r):  # of r / max|r|: the right-hand side of a derivative may be outside the range of single precision
            size = jnp.maximum(jnp.max(jnp.abs(r)), jnp.finfo(r.dtype).tiny)
            return size * _inverse(cfg, single)((r / size).astype(jnp.float32)).astype(r.dtype)
    dot = SPLIT_DOT if cfg.devices > 1 else {}
    held = jax.lax.stop_gradient
    s_held, x0_held = held((s, x0))
    matvec = op.apply if faces is None else lambda v: op._apply(v, c)
    matvec_held = lambda v: op._apply(v, held(c))
    rtol = cfg.rtol / 3 if scaled else cfg.rtol  # the exponent -0.45 leaves a larger error than -1/2 at the same residual

    def primal_solve(mv, b):
        start = jnp.where(jnp.sum((b - mv(x0_held)) ** 2) < 1e6 * jnp.sum(b**2), x0_held, 0.0)
        sol = pcg(mv, b, x0=start, precond=lambda r: s_held * inverse(s_held * r / volume), rtol=rtol, max_steps=cfg.pcg_steps, **dot)
        bad = (sol.status == NONFINITE) | (sol.status == PRECONDITIONER_BREAKDOWN) | (sol.status == NON_POSITIVE_CURVATURE)
        return jnp.where(bad, jnp.nan, sol.x), (sol.iterations, sol.status)

    # Hold the primal result y and express x = y + A^-1 (rhs - A y) so every derivative (JVP and VJP) solves in double
    # precision from x0=None (never reusing the primal warm start) and returns NaN on any non-convergence.
    # In the primal pass rhs - A y - stop_gradient(rhs - A y) is zero, so deriv_solve does not run.
    y, (iterations, status) = primal_solve(matvec_held, held(rhs))

    def deriv_solve(mv, b):
        def run(_):
            sol = pcg(mv, b, x0=None, precond=lambda r: s_held * _inverse(cfg, laplacian)(s_held * r / volume), rtol=rtol, max_steps=cfg.pcg_steps, **dot)
            return jnp.where(sol.status == CONVERGED, sol.x, jnp.nan)
        return jax.lax.while_loop(lambda q: q[1], lambda q: (run(None), False), (jnp.zeros_like(b), jnp.any(b != 0)))[0]

    r = rhs - matvec(y)
    x = y + jax.lax.custom_linear_solve(matvec, r - held(r), deriv_solve, transpose_solve=deriv_solve, symmetric=True)
    return c, x, iterations, status


def _centre(f, ax):
    return 0.5 * (_cut(f, ax, 0, -1) + _cut(f, ax, 1, 0))


def _to_faces(q, w, ax, lo=None, hi=None):
    """Linear interpolation of cell values to the n + 1 faces of axis ax."""
    qp, wp = _pad(q, ax, lo, hi), _wpad(w[ax], ax)
    wl, wr = _cut(wp, ax, 0, -1), _cut(wp, ax, 1, 0)
    return (_cut(qp, ax, 0, -1) * wr + _cut(qp, ax, 1, 0) * wl) / (wl + wr)


def _ddx(q, ax, w, lo, hi):
    qp, wp = _pad(q, ax, lo, hi), _wpad(w[ax], ax)
    return (_cut(qp, ax, 2, 0) - _cut(qp, ax, 0, -2)) / (0.5 * _cut(wp, ax, 0, -2) + _cut(wp, ax, 1, -1) + 0.5 * _cut(wp, ax, 2, 0))


def _segment_field(points, a, b, core):
    """B per ampere of a straight filament from a to b; `core` only removes the singularity on the filament.

    Outside an axisymmetric conductor this is exact, and the gas is always outside the rods."""
    t = (b - a) / np.linalg.norm(b - a)
    ra, rb = points - a, points - b
    pa, pb = ra @ t, rb @ t
    rho2 = np.sum(ra**2, -1) - pa**2 + core**2
    term = pa / np.sqrt(np.sum(ra**2, -1) + core**2) - pb / np.sqrt(np.sum(rb**2, -1) + core**2)
    return 1e-7 * np.cross(t, ra) * (term / rho2)[..., None]


def hsu_decay(current, rc, j_max):
    """b of Hsu's density j_max exp(-b r) cut at r = rc that carries ``current``: I = pi rc^2 j_max 2 P(2, b rc) / (b rc)^2.

    That is below pi rc^2 j_max (the uniform profile, b = 0) for every b > 0, so a larger current raises.
    """
    q = current / (np.pi * rc**2 * j_max)
    if not 0.0 < q < 1.0:
        raise ValueError(f"|current| {current:.0f} A not in (0, pi cutoff_radius^2 j_max = {np.pi * rc**2 * j_max:.0f} A), the range of the Hsu profile")
    return brentq(lambda x: 2 * gammainc(2, x) / x**2 - q, 1e-30, np.sqrt(2 / q) + 1, xtol=1e-15, rtol=1e-15) / rc


def setup(cfg: Arc):
    """Grid, cathode geometry, current sinks, rod fields and elliptic operators for `cfg`."""
    if cfg.sheath and (cfg.cathode != "thermionic" or not 0.0 < cfg.sheath_floor < 60.0 or cfg.emit_width <= 0.0):
        raise ValueError("sheath needs cathode = 'thermionic', 0 < sheath_floor < 60 V and emit_width > 0")
    _sharding(cfg)  # checks cfg.devices
    if any(a[2] <= 0 for a in cfg.axes):
        raise ValueError("every rod axis needs a positive z component (pointing up, away from the anode)")
    n, w = cfg.shape, widths(cfg)
    x, y, z = (0.5 * (np.asarray(e)[1:] + np.asarray(e)[:-1]) for e in cfg.edges)
    pts, vol = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1), _volume(w)
    solid, sink, b_ext, t0 = np.zeros(n, bool), np.zeros(n), np.zeros(n + (3,)), np.full(n, cfg.t_ambient)
    off_axis, height = np.full(n, np.inf), np.zeros(n)  # distance from the nearest rod axis, and from its tip along it
    path = np.zeros(n)  # per sink cell: mean half-width between its centre and the cathode faces, over their area
    alpha, mirror, core = np.deg2rad(cfg.cone_half_angle), np.array([1.0, 1.0, -1.0]), 0.25 * min(v.min() for v in w)
    d_tip = float(min(np.min(w[0]), np.min(w[1])))
    bodies = []
    for tip, axis, current in zip(np.array(cfg.tips), np.array(cfg.axes), cfg.currents):
        axis = axis / np.linalg.norm(axis)
        s = (pts - tip) @ axis
        r = np.sqrt(np.maximum(np.sum((pts - tip) ** 2, -1) - s**2, 0.0))
        # Seal the sub-cell cone apex sliver (0 <= s < 1.5 d_tip) so gas cannot vent through the solid rod axis when tip_radius = 0
        r_cone = np.maximum(cfg.tip_radius + s * np.tan(alpha), 0.75 * d_tip * (s < 1.5 * d_tip))
        bodies.append((s >= 0) & (r <= np.minimum(cfg.rod_radius, r_cone)))
        height, off_axis = np.where(r < off_axis, s, height), np.minimum(off_axis, r)
        solid |= bodies[-1]
        top = tip + cfg.lead_length * axis
        # Inside the domain the rod current is part of the grid current: in the conducting rod ("thermionic") or as the
        # closure current j_rod below; only the part of the rod outside the domain is a filament.
        exit_s = s[bodies[-1]].max() if cfg.cathode == "thermionic" else (cfg.edges[2][-1] - tip[2]) / axis[2]
        start = tip + axis * exit_s
        b_ext += current * (_segment_field(pts, start, top, core) + _segment_field(pts, top * mirror, start * mirror, core))
        root = tip - axis * tip[2] / axis[2]  # where the rod axis meets the anode
        f = np.clip((pts - root) @ (tip - root) / np.sum((tip - root) ** 2), 0.0, 1.0)
        dist = np.linalg.norm(pts - root - f[..., None] * (tip - root), axis=-1)
        t0 = np.maximum(t0, cfg.t_ambient + (cfg.t_init - cfg.t_ambient) * np.exp(-((dist / cfg.r_init) ** 2)))
    held, above, ends = np.zeros(n, bool), np.zeros(n, bool), []  # rod cells at the prescribed temperature; gas that carries no current; per conducting rod, its end
    live = [k for k, c in enumerate(cfg.currents) if c != 0.0]  # the rods that carry current, in the order of the loop below
    j_rod, plane_j = np.zeros(n + (3,)), np.zeros(n + (3,))  # current that closes each prescribed cathode sink through its rod, for the magnetic field only
    for body, tip, axis, current in zip(bodies, np.array(cfg.tips), np.array(cfg.axes), cfg.currents):
        if current == 0.0:
            continue
        axis = axis / np.linalg.norm(axis)
        s = (pts - tip) @ axis
        r = np.sqrt(np.maximum(np.sum((pts - tip) ** 2, -1) - s**2, 0.0))
        if cfg.cathode == "thermionic":  # the current leaves through the last millimetre of the rod
            end = np.where(body, s, -np.inf) > s[body].max() - 1e-3
            sink += current * end / np.sum(end * vol)
            held |= end
            probe = body & ~end & (s > s[body].max() - 1.5e-3)  # the half millimetre of rod under the held end
            if cfg.rod_length and not (probe.any() and cfg.rod_length > s[end].mean() + 1e-3):
                raise ValueError("rod_length needs rod cells in the half millimetre under each rod's held end, and a holder beyond the domain")
            ends.append((end, probe / max(probe.sum(), 1), s[probe].mean() if probe.any() else 0.0, s[end].mean(), live[len(ends)]))
            continue
        b, rc = hsu_decay(abs(current), cfg.cutoff_radius, cfg.j_max), cfg.cutoff_radius
        # Above the tip plane the rod carries the current with the plane's profile (the continuation that Hsu's Eq. 4,
        # B from the enclosed current, implies); it enters only the magnetic field.
        j_rod += (np.sign(current) * cfg.j_max * np.exp(-b * r) * ((s > 0) & (r < rc)))[..., None] * axis
        if cfg.cathode == "plane":
            # Hsu, Etemadi and Pfender (1983), Sec. II C: the axial density j_max exp(-b r) on the plane through the tip
            # normal to the rod, out to the cutoff radius, with b from the current (their Eq. 10); nothing flows above it.
            dz = float(np.min(w[2][np.abs(z - tip[2]) < 1.5 * w[2].max()]))  # axial spacing at the tip: one cell layer
            layer = (s <= 0) & (s > -dz) & (r < rc) & ~solid
            if not layer.any():
                raise ValueError("no gas cell under the tip plane: refine the grid near the tip")
            here = current * layer * np.exp(-b * r) / np.sum(layer * np.exp(-b * r) * vol)
            sink += here
            # The prescribed density is a flux through the plane, the top face of the layer: the face average that gives the
            # cell-centred current of a layer cell (for J x B and B) includes it, half of sink * dz along the rod.
            plane_j += (0.5 * cfg.plane_face * here * dz)[..., None] * axis
            above |= s > 0
        else:  # on the faces of the cone: "cone" per area normal to the rod, "surface" per area of the cone
            wet, reach = np.zeros(n), np.zeros(n)  # per gas cell: weighted cathode face area, and that area times half-width
            for ax in range(3):
                for sh in (1, -1):  # the cathode is the neighbour on the lower (sh = 1) or upper (sh = -1) side
                    nb = np.roll(body, sh, ax)
                    nb[tuple(slice(None) if i != ax else (0 if sh == 1 else -1) for i in range(3))] = False
                    facing = 1.0 if cfg.cathode == "surface" else max(0.0, -sh * axis[ax])
                    wet += nb * vol / _r(w[ax], ax) * facing
                    reach += nb * vol / 2 * facing
            path += reach / np.where(wet > 0, wet, np.inf) ** 2 * ~solid
            if cfg.cathode == "surface":  # I = 2 pi sin(alpha) j_max / b^2 with the distance r / sin(alpha) along the cone
                b, r = np.sqrt(2 * np.pi * np.sin(alpha) * cfg.j_max / abs(current)), r / np.sin(alpha)
            else:
                b = np.sqrt(2 * np.pi * cfg.j_max / abs(current))  # I = 2 pi j_max / b^2
            wet = wet * ~solid * np.exp(-b * r) * (s < cfg.rod_radius / np.tan(alpha))  # the cone only, not the shaft
            sink += current * wet / (wet.sum() * vol)
    anode = np.full(n[:2] + (1,), cfg.t_anode)
    if cfg.anode_profile:  # e.g. a measured plasma temperature next to the anode, as Hsu et al. (1983) used
        r_p, t_p = np.array(cfg.anode_profile).T
        anode = np.interp(np.hypot(*np.meshgrid(x, y, indexing="ij")), r_p, t_p)[..., None]
    if cfg.anode_field:
        from scipy.interpolate import RegularGridInterpolator
        m = np.load(cfg.anode_field)
        put = RegularGridInterpolator((m["x"], m["y"]), m["T"], bounds_error=False, fill_value=cfg.t_anode)  # beyond the map (the hearth round a button): t_anode
        anode = put(np.stack(np.meshgrid(x, y, indexing="ij"), -1))[..., None]
    t0[solid] = cfg.t_cathode
    t0[held] = cfg.t_rod
    lines = []  # per electrode: flat indices of the cells on its axis continued to the anode, the one under the tip first
    for tip, axis in zip(np.array(cfg.tips), np.array(cfg.axes)):
        iz = np.where(z < tip[2])[0][::-1]
        q = tip - axis[None, :] / axis[2] * (tip[2] - z[iz])[:, None]
        lines.append(np.ravel_multi_index((np.abs(x[None] - q[:, :1]).argmin(1), np.abs(y[None] - q[:, 1:2]).argmin(1), iz), n))
    lines = np.array([np.pad(v, (0, max(map(len, lines)) - len(v)), mode="edge") for v in lines])
    # momentum-flux planes at 1/4, 1/2 and 3/4 of the lowest tip height; per electrode the cells of the plane nearest in
    # azimuth to its tip (all cells for a tip on the z axis), to follow each jet wherever it leaves the rod axis
    planes = [int(np.argmin(np.abs(z - f * min(t[2] for t in cfg.tips)))) for f in (0.25, 0.5, 0.75)]
    az = np.arctan2(pts[..., 0, 1], pts[..., 0, 0])
    gap = lambda t: np.abs(np.angle(np.exp(1j * (az - np.arctan2(t[1], t[0])))))
    near = np.argmin([gap(t) if np.hypot(t[0], t[1]) > 0 else np.zeros_like(az) for t in cfg.tips], axis=0)
    sectors = np.array([near == k for k in range(len(cfg.tips))], float)
    return dict(path=jnp.asarray(path), anode_T=jnp.asarray(anode), axis_cells=jnp.asarray(lines), sink_peak=int(np.argmax(np.abs(sink))), held=jnp.asarray(held, jnp.float64), off_axis=jnp.asarray(off_axis),
        bodies=jnp.asarray(np.array(bodies), jnp.float64), height=jnp.asarray(height),
        ends=tuple((jnp.asarray(e, jnp.float64), jnp.asarray(pr), float(sp), float(se), k) for e, pr, sp, se, k in ends),
        dead=jnp.asarray(above & ~solid, jnp.float64),
        j_rod=jnp.asarray(np.moveaxis(j_rod, -1, 0)), plane_j=jnp.asarray(np.moveaxis(plane_j, -1, 0)), boundary=_boundary_kernel(cfg, x, y, z),
        planes=planes, sectors=jnp.asarray(sectors), area=jnp.asarray(np.outer(w[0], w[1])),
        x=x, y=y, z=z, gasmask=jnp.asarray(~solid, jnp.float64), sink=jnp.asarray(sink),
        b_ext=jnp.asarray(np.moveaxis(b_ext + np.asarray(cfg.b_uniform), -1, 0)),
        T0=jnp.asarray(t0), gas=load(cfg.gas),
        layer=sheath.table(jnp.linspace(1500.0, 5000.0, 141), jnp.linspace(cfg.sheath_floor, 60.0, 115), work_function=cfg.cathode_work_function, richardson=cfg.richardson,
                           cooling_work_function=cfg.cathode_cooling) if cfg.sheath else None,
        layer_bare=sheath.table(jnp.linspace(1500.0, 5000.0, 141), jnp.linspace(cfg.sheath_floor, 60.0, 115), work_function=cfg.bare[0], richardson=cfg.bare[1]) if cfg.sheath and cfg.emit_above else None,
        op_phi=flux_form_operator(w, PHI_ENDS, 1.0, 0.0, 1.0), op_p=flux_form_operator(w, P_ENDS, 1.0, 0.0, 1.0),
        fd_phi=fast_diagonal(w, PHI_ENDS), fd_p=fast_diagonal(w, P_ENDS),
        fd_axy=fast_diagonal(w, ("dirichlet", "dirichlet", "dirichlet")),
        fd_az=fast_diagonal(w, ("dirichlet", "dirichlet", ("neumann", "dirichlet"))),
    )


def initial(geo):
    n = geo["T0"].shape
    return State(geo["T0"], jnp.zeros((3,) + n), tuple(jnp.zeros(n[:ax] + (n[ax] + 1,) + n[ax + 1:]) for ax in range(3)), jnp.zeros(n), jnp.zeros(n))


def _boundary_kernel(cfg, x, y, z, block=8):
    """Data for Biot-Savart values of A on the outer faces: current summed over blocks of block^3 cells, kernels
    1/|P - X| plus or minus the image below the anode, for the face centres P of the x, y and top faces."""
    w = widths(cfg)

    def mirrored(n):  # one block on the middle and the rest counted outward: mirror images on a grid symmetric about 0
        off, half = np.arange(n) - (n - 1) / 2, 0.5 * min(n, block - (n - block) % 2)
        ring = np.where(np.abs(off) < half, 0, np.floor((np.abs(off) - half) / block) + 1)
        return np.unique(np.sign(off) * ring, return_inverse=True)[1]
    ids = [mirrored(len(x)), mirrored(len(y)), np.arange(len(z)) // block]
    nb = [i[-1] + 1 for i in ids]
    block_id = (ids[0][:, None, None] * nb[1] + ids[1][None, :, None]) * nb[2] + ids[2][None, None, :]
    vol = _volume(w)
    pts = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1)
    nblk = nb[0] * nb[1] * nb[2]
    centre = np.stack([np.bincount(block_id.ravel(), (pts[..., a] * vol).ravel(), nblk) for a in range(3)], -1)
    centre /= np.bincount(block_id.ravel(), np.broadcast_to(vol, pts.shape[:3]).ravel(), nblk)[:, None]
    e = [np.asarray(v) for v in cfg.edges]
    faces = []  # face-centre points (m1, m2, 3) of each face in FACES
    for ax, end in FACES:
        c = [x, y, z]
        c[ax] = np.array([e[ax][end]])
        faces.append(jnp.asarray(np.stack(np.meshgrid(*c, indexing="ij"), -1).squeeze(ax)))
    return dict(block_id=jnp.asarray(block_id.ravel()), faces=faces, centre=jnp.asarray(centre))


def _boundary_rhs(cfg, bk, Jv):
    """Right-hand side terms 2 g / w^2 and face values g that impose Biot-Savart values of A on the Dirichlet faces."""
    w = widths(cfg)
    Jb = [jax.ops.segment_sum(Jv[i].ravel(), bk["block_id"], bk["centre"].shape[0]) for i in range(3)]
    out, fg = [jnp.zeros(Jv.shape[1:]) for _ in range(3)], {}
    c, ci = bk["centre"], bk["centre"] * jnp.array([1.0, 1.0, -1.0])  # block centres and their images below the anode
    Jb = jnp.stack(Jb, -1)

    def values(p):  # A at one face point: A_x, A_y odd about the anode, A_z even
        d, di = 1.0 / jnp.linalg.norm(p - c, axis=-1), 1.0 / jnp.linalg.norm(p - ci, axis=-1)
        return MU0 / (4 * np.pi) * jnp.concatenate([(d - di) @ Jb[:, :2], (d + di) @ Jb[:, 2:]])
    for (ax, end), P in zip(FACES, bk["faces"]):
        # points in batches, so the kernel never holds more than ~2^20 entries (the full point-by-block array grows as N^(5/3))
        g = jax.lax.map(values, P.reshape(-1, 3), batch_size=max(1, 2**20 // c.shape[0])).reshape(P.shape)
        fg[(ax, end)] = g
        idx = [slice(None)] * 3
        idx[ax] = end
        for i in range(3):
            out[i] = out[i].at[tuple(idx)].add(2.0 * g[..., i] / w[ax][end] ** 2)
    return out, fg


def magnetic_field(cfg, geo, J):
    """B of the gas current J (3, nx, ny, nz) and of the rods: the current closed through each rod inside the domain, A from
    Biot-Savart values on the outer faces (images below the anode), the rod beyond the domain as a filament."""
    J = J + geo["j_rod"]
    w = widths(cfg)
    g, fg = _boundary_rhs(cfg, geo["boundary"], J * _volume(w))
    axy, az = _inverse(cfg, geo["fd_axy"]), _inverse(cfg, geo["fd_az"])
    A = [axy(MU0 * J[0] + g[0]), axy(MU0 * J[1] + g[1]), az(MU0 * J[2] + g[2])]

    def dA(i, ax):  # A_x and A_y are odd in z about the anode, A_z is even; A = fg on the five outer Dirichlet faces
        lo = ("odd" if i < 2 else None) if ax == 2 else 2.0 * jnp.expand_dims(fg[(ax, 0)][..., i], ax) - _cut(A[i], ax, 0, 1)
        hi = 2.0 * jnp.expand_dims(fg[(ax, -1)][..., i], ax) - _cut(A[i], ax, A[i].shape[ax] - 1, 0)
        return _ddx(A[i], ax, w, lo, hi)
    return jnp.stack([dA(2, 1) - dA(1, 2), dA(0, 2) - dA(2, 0), dA(1, 0) - dA(0, 1)]) + geo["b_ext"]


def _sigma(cfg, geo, pr, T):
    """Conductivity: the gas value above the floor; in a conducting cathode, tungsten, 1 / (5.3e-8 + 3.0e-10 (T - 300)) S/m."""
    rod = 1.0 / (5.3e-8 + 3.0e-10 * (T - 300.0)) if cfg.cathode == "thermionic" else cfg.sigma_floor
    gas = jnp.where(geo["dead"] > 0, cfg.sigma_floor, jnp.maximum(pr["sigma"], cfg.sigma_floor))  # no current above the tip plane
    return jnp.where(geo["gasmask"] > 0, gas, rod)


def rod_end(cfg, t_in, s_in, s_out, current, n=100, radiate=1.0, full=False):
    """Temperature, K, at the distance s_out from the tip of a tungsten rod that is at t_in at s_in and at cfg.t_holder at cfg.rod_length.

    Steady conduction along the rod with the Joule heating of `current` and grey-body radiation from its side to
    cfg.t_ambient (times `radiate`): (k A T')' + I^2 / (sigma A) - 2 pi R eps sigma_SB (T^4 - T_amb^4) = 0, with the
    tungsten properties of the rods in the domain. Second-order finite volumes on n cells. With `full`, also the largest
    residual of the heat balance of a cell, W (the monitor `rod_residual`). Checked for rods of 3.2 mm up to 0.1 m long
    and 400 A; longer rods need more cells. Differentiable in every argument."""
    R = cfg.rod_radius
    area, h = jnp.pi * R**2, (cfg.rod_length - s_in) / n
    k = lambda T: 174.0 * (T / 300.0) ** -0.28
    def residual(T):  # W per cell; T at the cell centres, the two ends prescribed
        Tf = jnp.concatenate([jnp.stack([t_in]), 0.5 * (T[1:] + T[:-1]), jnp.stack([cfg.t_holder + 0.0 * t_in])])
        grad = jnp.concatenate([jnp.stack([2.0 * (T[0] - t_in)]), T[1:] - T[:-1], jnp.stack([2.0 * (cfg.t_holder - T[-1])])]) / h
        flux = -k(Tf) * area * grad
        eps = jnp.clip(-0.0266 + 1.8197e-4 * T - 2.1946e-8 * T**2, 0.0, 1.0)
        return flux[:-1] - flux[1:] + h * (current**2 * (5.3e-8 + 3.0e-10 * (T - 300.0)) / area - radiate * 2.0 * jnp.pi * R * eps * STEFAN * (T**4 - cfg.t_ambient**4))
    lin = lambda a, b, f: (a**0.72 + f * (b**0.72 - a**0.72)) ** (1.0 / 0.72)  # conduction alone: T^0.72 is linear along the rod
    T = lin(t_in, cfg.t_holder + 0.0 * t_in, (jnp.arange(n) + 0.5) / n)
    # Implicit steps in time from the conduction profile, each twice the last (1 ms to 10^9 s), follow the rod to its
    # steady state: at high current it is hotter inside than at either end and Newton from the conduction profile fails.
    heat = 3.0e6 * area * h  # J/K per cell, a nominal heat capacity: only the path depends on it
    for m in range(40):
        T = jnp.maximum(T + jnp.linalg.solve(heat / (1e-3 * 2.0**m) * jnp.eye(n) - jax.jacfwd(residual)(T), residual(T)), 100.0)
    for _ in range(3):
        T = T - jnp.linalg.solve(jax.jacfwd(residual)(T), residual(T))
    x = (s_out - s_in) / h - 0.5  # position in cell centres
    i = jnp.clip(jnp.floor(x).astype(int), 0, n - 2)
    out = jnp.where(x < 0.0, t_in + (T[0] - t_in) * (x + 0.5) * 2.0, T[i] + (T[i + 1] - T[i]) * (x - i))
    return (out, jnp.max(jnp.abs(residual(T)))) if full else out


def _interior(ax):
    return (slice(None),) * ax + (slice(1, -1),)


def _layer_at(cfg, geo, ts, u):
    """Current density, heat flux, ion current density and electron temperature of the layer on a surface at ts, voltage u.

    With `emit_above` the surface is activated (thorium at the surface, `cathode_work_function`) above that temperature
    and bare tungsten below, blended over `emit_width`. Javidi Shirvan, Choquet and Nilsson (J. Phys. D 49, 485201, 2016) switch the
    current off below it; bare tungsten carries next to none there and leaves a cold cathode a path to light on."""
    hot = sheath.interpolate(geo["layer"], ts, u)
    if not cfg.emit_above:
        return dict(hot, work=cfg.cathode_cooling + 0.0 * hot["j"])
    cold, f = sheath.interpolate(geo["layer_bare"], ts, u), jax.nn.sigmoid((ts - cfg.emit_above) / cfg.emit_width)
    out = {k: f * hot[k] + (1.0 - f) * cold[k] for k in ("j", "q", "ions")}
    mean = lambda a, b: (f * hot["j"] * a + (1.0 - f) * cold["j"] * b) / out["j"]  # per unit current
    return dict(out, te=mean(hot["te"], cold["te"]), work=mean(cfg.cathode_cooling, cfg.bare[0]))


def _layer_heat(cfg, geo, T, layer, ax):
    """V per unit current on the interior faces along ax: the layer's heat to the tungsten, and what its electrons carry on.

    The tungsten's share is taken at the present surface temperature and at the voltage that carries the face's
    current at that temperature: between field updates a face keeps its current, so a surface that has warmed emits
    it at a lower voltage than U of the last update: to first order by the layer law's own slopes, and by no more than
    1 V. (With U held instead, the surface and the voltage overshoot each other from one field update to the next.) The electrons take what is left of U
    after the tungsten's share and the work function, so the face's power J U is split exactly. Where the
    layer model holds this is its 3.2 k_B T_e / e; elsewhere (no layer solution at low U, ends of the table) the
    difference is the monitor `layer_gap`."""
    gl, tl, tr = _cut(geo["gasmask"], ax, 0, -1), _cut(T, ax, 0, -1), _cut(T, ax, 1, 0)
    u, ts = layer[ax]["u"], jnp.where(gl > 0, tr, tl)
    shift = jnp.clip(layer[ax]["follow"] * (ts - layer[ax]["ts"]), -1.0, 1.0)  # V: the slope is unbounded where the emission saturates
    la = _layer_at(cfg, geo, ts, jnp.clip(u - shift, cfg.sheath_floor, geo["layer"]["u"][-1]))
    return la, la["q"] / la["j"], u - la["q"] / la["j"] - la["work"]


def _layer(cfg, geo, T, phi):
    """Per axis, the near-cathode layer on the interior faces between tungsten and gas, linearised about `phi`.

    The layer voltage U is the potential of the gas cell above that of the tungsten cell (the two half cells are part
    of the near-cathode region) and meltax.sheath gives the current density j(T_s, U) into the tungsten. About the
    voltage U0 of `phi` the face carries j(U0) + j'(U0) (U - U0): a conductance j' and a current source, so that
    successive field updates are Newton steps for the voltages at which the faces of each rod carry its current.
    Where j falls with U (a cold surface at a high voltage) the conductance is kept positive, 0.02 j / U, for the
    conjugate gradients: the fixed point is unchanged but the updates are then not Newton steps, and the monitor
    `layer_residual` says how far the faces are from the law. Below `sheath_floor` and above the layer table the
    face is ohmic, j U / U_end with j at that end. Also the law's current density j and electron temperature, K."""
    g, out = geo["gasmask"], []
    for ax in range(3):
        gl, gr, tl, tr, pl, pr = (_cut(q, ax, a, b) for q in (g, T, phi) for a, b in ((0, -1), (1, 0)))
        ts, u = jnp.where(gl > 0, tr, tl), jnp.where(gl > 0, pl - pr, pr - pl)
        top = geo["layer"]["u"][-1]
        u0, inside = jnp.clip(u, cfg.sheath_floor, top), (u > cfg.sheath_floor) & (u < top)
        la, dj = jax.jvp(lambda v: _layer_at(cfg, geo, ts, v), (u0,), (jnp.ones_like(u0),))
        j, j_t = la["j"], jax.jvp(lambda t: _layer_at(cfg, geo, t, u0)["j"], (ts,), (jnp.ones_like(ts),))[1]
        rises = dj["j"] > 0  # elsewhere the denominator is 1: 1 / 1e-300 squared would give reverse mode 0 times infinity
        follow = jnp.where(rises, j_t / jnp.where(rises, jnp.maximum(dj["j"], 1e-300), 1.0), 0.0)  # V/K by which the voltage falls as the surface warms at a fixed current
        c = jnp.where(inside, jnp.maximum(dj["j"], 0.02 * j / u0), j / u0)
        face = (gl + gr == 1.0) * 1.0
        out.append(dict(face=face, conductance=c, u=u, source=face * jnp.where(gl > 0, 1.0, -1.0) * (j - c * u0) * inside, te=la["te"], j=jnp.where(inside, j, j * u / u0), ts=ts, follow=follow))
    return out


def cathode_surface(cfg, geo, T, Jf, layer=None):
    """Heat sources of a thermionic cathode surface, W/m^3 in the cells on either side of it, and surface totals.

    On every face between tungsten at T_s and gas the current density j splits into electrons, at most the
    Richardson value A T_s^2 exp(-e phi / k_B T_s), and ions for the rest; the tungsten gains j_i V_i and loses
    j_e phi and the grey-body radiation eps(T_s) sigma_SB T_s^4 (Lowke, Morrow and Haidar, J. Phys. D 30, 2033,
    1997, Eqs. 8 and 9); `emission_cooling` replaces phi in the loss only. This source takes nothing from the gas;
    the gas heats the tungsten by conduction across the same faces (see _diffusion).

    With `layer` (see _layer) the tungsten gains instead the layer's heat per unit current, at the present T_s and the
    layer's voltage, times j, less the radiation."""
    w, g = widths(cfg), geo["gasmask"]
    source, totals = 0.0, dict(current=0.0, ions=0.0, ion_heating=0.0, emission_cooling=0.0, radiation=0.0, radius2=0.0)
    for ax in range(3):
        gl, gr, tl, tr = (_cut(q, ax, a, b) for q in (g, T) for a, b in ((0, -1), (1, 0)))
        j, ts = jnp.abs(_cut(Jf[ax], ax, 1, -1)), jnp.where(gl > 0, tr, tl)  # interior faces; T_s on the tungsten side
        face = (gl + gr == 1.0) * 1.0
        j_e = jnp.minimum(j, cfg.richardson * ts**2 * jnp.exp(-QE * cfg.cathode_work_function / (KB * ts)))
        ions = (j - j_e) * cfg.ionisation_potential
        eps = jnp.clip(-0.0266 + 1.8197e-4 * ts - 2.1946e-8 * ts**2, 0.0, 1.0)  # tungsten, 400 to 3600 K
        cooling = j_e * jnp.where(cfg.emission_cooling != 0, cfg.emission_cooling, cfg.cathode_work_function)  # not `or`: the field may be traced
        if layer is not None:
            la, to_rod, _ = _layer_heat(cfg, geo, T, layer, ax)
            into = _cut(Jf[ax], ax, 1, -1) * jnp.where(gl > 0, 1.0, -1.0)  # signed, from the gas into the tungsten, as the electrons' share in energy_terms
            j_e, ions, cooling = j * (1.0 - la["ions"] / la["j"]), into * to_rod, 0.0 * j  # the layer's net heat, booked as `ion_heating`
        solid, gas = face * (ions - cooling - eps * STEFAN * ts**4), 0.0 * face
        pad = [(0, 0)] * 3
        pad[ax] = (0, 1)
        left = jnp.pad(jnp.where(gl > 0, gas, solid), pad) / _r(w[ax], ax)  # the cell below each face
        pad[ax] = (1, 0)
        source = source + left + jnp.pad(jnp.where(gr > 0, gas, solid), pad) / _r(w[ax], ax)
        area = _cut(_volume(w) / _r(w[ax], ax) * jnp.ones_like(g), ax, 1, 0) * face
        for k, v in dict(current=j, ions=j - j_e, ion_heating=ions, emission_cooling=cooling, radiation=eps * STEFAN * ts**4,
                         radius2=j * _cut(geo["off_axis"], ax, 0, -1) ** 2).items():
            totals[k] = totals[k] + jnp.sum(v * area)
    return source, totals


def attachment(cfg, geo, Jf, layer=None):
    """Per cathode, the current-weighted mean distance of its surface from the tip along the rod, m: where its arc sits.

    With `layer` (see _layer), the current-weighted mean of its voltage instead, V."""
    w, g = widths(cfg), geo["gasmask"]
    num, den = 0.0, 0.0
    for ax in range(3):
        gl, gr = _cut(g, ax, 0, -1), _cut(g, ax, 1, 0)
        ja = jnp.abs(_cut(Jf[ax], ax, 1, -1)) * (gl + gr == 1.0) * _cut(_volume(w) / _r(w[ax], ax) * jnp.ones_like(g), ax, 1, 0)
        body = jnp.stack([jnp.where(gl > 0, _cut(b, ax, 1, 0), _cut(b, ax, 0, -1)) for b in geo["bodies"]])  # tungsten side of each face
        h = jnp.where(gl > 0, _cut(geo["height"], ax, 1, 0), _cut(geo["height"], ax, 0, -1)) if layer is None else layer[ax]["u"]
        num, den = num + jnp.sum(body * ja * h, (1, 2, 3)), den + jnp.sum(body * ja, (1, 2, 3))
    return num / jnp.maximum(den, 1e-300)


def _held(cfg, geo, T):
    """Temperature of the held end of each conducting rod, cfg.t_rod or that of the rod beyond the domain (rod_end), and that solve's residual, W."""
    if cfg.cathode != "thermionic" or not cfg.rod_length or not geo["ends"]:
        return cfg.t_rod * geo["held"], 0.0
    rods = [(end, rod_end(cfg, jnp.sum(probe * T), sp, se, jnp.asarray(cfg.currents)[k], full=True)) for end, probe, sp, se, k in geo["ends"]]
    return sum(end * t for end, (t, _) in rods), jnp.max(jnp.stack([r for _, (_, r) in rods]))


def fields(cfg, geo, T, phi0):
    """Potential, face and cell current density, Joule heating, magnetic field and Lorentz force for T."""
    geo, T, phi0 = _split(cfg, _place(cfg, (geo, T, phi0)))  # placed: fields() also runs outside jit
    w, sigma = widths(cfg), _sigma(cfg, geo, geo["gas"](T), T)
    layer = _layer(cfg, geo, T, phi0) if cfg.sheath else None
    faces = None if layer is None else lambda c: tuple(ci.at[_interior(ax)].set(jnp.where(la["face"], la["conductance"], ci[_interior(ax)])) for ax, (ci, la) in enumerate(zip(c, layer)))
    source = [jnp.zeros(T.shape[:ax] + (T.shape[ax] + 1,) + T.shape[ax + 1:]) for ax in range(3)]  # face currents that do not follow the potential
    if layer is not None:
        source = [so.at[_interior(ax)].set(la["source"]) for ax, (so, la) in enumerate(zip(source, layer))]
    c, phi, iterations, status = _elliptic(geo["op_phi"], geo["fd_phi"], sigma, -_volume(w) * (geo["sink"] + _divergence(source, w)), phi0, cfg, _volume(w), True, faces)
    Jf = tuple(so - f for so, f in zip(source, _gradient_flux(c, PHI_ENDS, phi)))
    extra = {}
    if layer is not None:  # the heat terms take the voltages of this potential, not of the one linearised about
        about, layer, amps, off, gap, moved = layer, _layer(cfg, geo, T, phi), 0.0, 0.0, 0.0, 0.0
        for ax, la in enumerate(layer):
            area = la["face"] * _cut(_volume(w) / _r(w[ax], ax) * jnp.ones_like(T), ax, 1, 0)
            ja = Jf[ax][_interior(ax)] * jnp.where(_cut(geo["gasmask"], ax, 0, -1) > 0, 1.0, -1.0) * area  # A from the gas into the tungsten through each layer face
            lh = _layer_heat(cfg, geo, T, layer, ax)
            amps, off = amps + jnp.sum(jnp.abs(ja)), off + jnp.sum(jnp.abs(ja - la["j"] * area))
            gap, moved = gap + jnp.sum(ja * (lh[2] - 3.2 * KB / QE * lh[0]["te"])), moved + jnp.sum(jnp.abs(ja) * (la["u"] - about[ax]["u"]) ** 2)
        # A face at saturated emission is nearly a current source in the linearisation, and far from the voltages linearised
        # about the solution can leave the range in which that holds; the next update therefore linearises about a
        # potential at most sheath_step (rms over the current) away, which reaches the same fixed point.
        damp = jnp.minimum(1.0, cfg.sheath_step / jnp.sqrt(jnp.maximum(moved / jnp.maximum(amps, 1e-300), 1e-300)))
        extra = dict(layer_residual=off / jnp.maximum(amps, 1e-300), layer_gap=gap, phi_next=phi0 + damp * (phi - phi0))
    J = jnp.stack([_centre(Jf[ax], ax) for ax in range(3)]) + geo["plane_j"]
    joule = 0.0
    for ax in range(3):  # each face dissipates J times the potential jump, shared by its two cells (a boundary face: one cell)
        e = np.ones(T.shape[ax] + 1)
        e[[0, -1]] = 2.0
        heat = -Jf[ax] * _jump(phi, ax) * _r(e, ax)
        if layer is not None:  # the power of a layer face goes to the tungsten and to the electrons (cathode_surface, energy_terms)
            heat = heat.at[_interior(ax)].multiply(1.0 - layer[ax]["face"])
        joule = joule + _centre(heat, ax) / _r(w[ax], ax)
    held = _held(cfg, geo, T)
    amps = geo["sink"] * _volume(w)  # current entering the cathode from each cell
    drop = amps * geo["path"] / sigma  # V across the half cell between the cell centre and the cathode surface
    volts = jnp.sum(amps * (drop - phi)) / jnp.sum(amps)  # current-weighted cathode potential below the anode
    B = magnetic_field(cfg, geo, J)
    return dict(phi=phi, Jf=Jf, J=J, joule=joule + geo["sink"] * drop, sigma=sigma, volts=volts, B=B, force=jnp.cross(J, B, axis=0), pcg=iterations, pcg_status=status, layer=layer, **extra,
                volts_axis=-_pick(phi, geo["sink_peak"]), t_held=held[0], rod_residual=held[1])


@_placed
def energy_terms(cfg, geo, T, F, em, pr):
    """Volumetric terms of the enthalpy equation, W/m^3, as a dict; pr are the gas properties at T.

    Between field updates the current is held, so the Joule heating J^2 / sigma follows the present sigma."""
    w, g, m = widths(cfg), geo["gasmask"], cfg.electron_enthalpy
    def carried(ax):  # m times the temperature of the electrons crossing each face; across a cathode face, between the two choices of cold_emission
        up = m * _upwind(T, -em["Jf"][ax], w, ax)
        if cfg.cathode != "thermionic" or cfg.cold_emission == 1.0 and not cfg.sheath:
            return up
        gl, gr, tl, tr = (_cut(_pad(q, ax), ax, i, i - 1) for q in (g, T) for i in (0, 1))
        if cfg.sheath:  # the layer hands the gas 3.2 k_B T_e / e per unit current (Benilov, Cunha and Naidis 2005, Eq. 10), whatever m
            return up.at[_interior(ax)].set(jnp.where(em["layer"][ax]["face"] > 0, _layer_heat(cfg, geo, T, em["layer"], ax)[2] * QE / (2.5 * KB), up[_interior(ax)]))
        return jnp.where(gl != gr, cfg.cold_emission * up + (1.0 - cfg.cold_emission) * m * jnp.where(gl > 0, tl, tr), up)
    electron = sum((jnp.diff(em["Jf"][ax] * carried(ax), axis=ax)  # electrons drift against J
                    - m * T * jnp.diff(em["Jf"][ax], axis=ax)) / _r(w[ax], ax) for ax in range(3))
    wall = m * geo["sink"] * (cfg.t_cathode - T) * (cfg.cathode != "plane")  # electrons emitted by a surface arrive at its temperature
    electron = g * (electron + wall) * 2.5 * KB / QE
    h_in = geo["gas"](jnp.asarray(cfg.t_ambient))["h"]
    k = jnp.where(g > 0, pr["k"], 174.0 * (T / 300.0) ** -0.28 if cfg.cathode == "thermionic" else BIG)  # tungsten, W/(m K)
    surface = cathode_surface(cfg, geo, T, em["Jf"], em["layer"])[0] if cfg.cathode == "thermionic" else 0.0 * T
    return dict(cathode=surface, joule=em["joule"] * em["sigma"] / _sigma(cfg, geo, pr, T), radiation=-4 * jnp.pi * cfg.radiation_scale * pr["nec"] * g,
                electron=electron, conduction=_diffusion(T, k, w, geo["anode_T"], *((g, pr["kint"], cfg.sheath) if cfg.cathode == "thermionic" else ()), wall=_wall_mean(geo, pr, T)), advection=-g * _advection(pr["h"], F, w, h_in, cfg.upwind))


@_placed
def step(cfg: Arc, geo, s: State, em):
    """One pseudo-time step at fixed electromagnetic fields `em`; returns the new state and monitoring scalars."""
    geo, s, em = _split(cfg, (geo, s, em))
    w, g, gas = widths(cfg), geo["gasmask"], geo["gas"]
    pr = gas(s.T)
    rho0, speed = pr["rho"], sum(jnp.abs(s.u[ax]) / _r(w[ax], ax) for ax in range(3))
    inv_d2 = sum(2.0 / _r(w[ax], ax) ** 2 for ax in range(3))
    drift = 2.5 * KB / QE * sum(jnp.abs(em["J"][ax]) / _r(w[ax], ax) for ax in range(3)) / (rho0 * pr["cp"])
    dt_flow = cfg.cfl / jnp.max(g * (speed + inv_d2 * pr["mu"] / rho0))
    terms = energy_terms(cfg, geo, s.T, s.F, em, pr)
    rate = sum(terms.values()) / (rho0 * pr["cp"])
    kmax = pr["k"].at[:, :, :1].max(_wall_mean(geo, pr, s.T))  # the anode half cell may conduct more than the cell's own k
    dt_T = cfg.cfl / (speed + drift + inv_d2 * kmax / (rho0 * pr["cp"]))  # local pseudo-time step of each cell
    # At a held current the Joule heating falls as sigma rises with T; that feedback is taken implicitly.
    stiff = jnp.maximum(terms["joule"] * jnp.log(_sigma(cfg, geo, gas(s.T + 50.0), s.T + 50.0) / _sigma(cfg, geo, pr, s.T)) / 50.0 / (rho0 * pr["cp"]), 0.0)
    damped = rate / (1.0 + dt_T * stiff)
    dt_T = jnp.minimum(dt_T, cfg.dT_max / jnp.maximum(jnp.abs(damped), 1e-30))
    if cfg.local_time:
        dt, rate = dt_flow, damped
    else:  # time-accurate: every gas cell, the flow and the continuity source share one step, the smallest of all the limits
        dt = jnp.minimum(dt_flow, jnp.min(jnp.where(g > 0, dt_T, jnp.inf)))
        dt_T, rate = dt, rate / (1.0 + dt * stiff)
    T = jnp.where(g > 0, jnp.clip(s.T + dt_T * rate, gas.t0, gas.t0 + gas.dt * (gas.table.shape[0] - 1)), cfg.t_cathode)
    if cfg.cathode == "thermionic":  # tungsten: explicit conduction at its own stability limit (any heat capacity gives the same steady state)
        heat = sum(terms.values()) * cfg.cfl / (inv_d2 * 174.0 * (s.T / 300.0) ** -0.28)
        cap = cfg.dT_max / (16 * cfg.em_every if cfg.sheath else 4)  # with a layer the emission follows T_s only at field updates
        T = jnp.where(g > 0, T, jnp.where(geo["held"] > 0, em["t_held"], s.T + jnp.clip(heat, -cap, cap)))
    rho = gas(T)["rho"]
    drho_dt = 0.0 * rho if cfg.local_time else g * (rho - rho0) / dt  # unsteady mass continuity div(rho u) + drho/dt = 0
    mu, rho_inf = jnp.where(g > 0, pr["mu"], BIG), gas(jnp.asarray(cfg.t_ambient))["rho"]
    div_u = sum(_ddx(s.u[ax], ax, w, "odd" if ax == 2 else None, None) for ax in range(3))
    u_hat = []
    for i in range(3):  # predictor without the pressure gradient
        extra = sum(_ddx(pr["mu"] * _ddx(s.u[j], i, w, "odd" if i == 2 else None, None), j, w, None, None) for j in range(3))
        extra = extra - _ddx(2.0 / 3.0 * pr["mu"] * div_u, i, w, None, None)
        rhs = -_advection(s.u[i], s.F, w, order=cfg.upwind) + _diffusion(s.u[i], mu, w, 0.0) + extra + em["force"][i]
        rhs = rhs - (rho - rho_inf) * cfg.gravity * (i == 2)
        u_hat.append(g * (s.u[i] + dt * rhs / rho))
    F_hat = [_to_faces(rho * u_hat[ax], w, ax) * (_centre(_pad(g, ax, 0.0 if ax == 2 else None), ax) >= 1.0) for ax in range(3)]
    pb = _opening(s.F, rho, g) if cfg.opening else {}
    b = _face_flux(geo["op_p"].with_coefficients(conductivity=jnp.maximum(g, 1e-8)), pb)
    rhs_p = -_volume(w) * (_divergence(F_hat, w) + drho_dt) / dt + _volume(w) * _divergence(b, w)
    c_p, p, iterations, status = _elliptic(geo["op_p"], geo["fd_p"], jnp.maximum(g, 1e-8), rhs_p, s.p, cfg, _volume(w), False)
    F = tuple(f_hat - dt * (f + bf) for f_hat, f, bf in zip(F_hat, _gradient_flux(c_p, P_ENDS, p), b))
    u = []
    for ax in range(3):  # cell pressure gradient from face values: the gas-side value at a wall, p = 0 on open faces
        pp, gp, wp = _pad(p * g, ax, None if ax == 2 else "odd", "odd"), _pad(g, ax, 0.0 if ax == 2 else None), _wpad(w[ax], ax)
        for end, i in ((0, 0), (-1, p.shape[ax] + 1)):  # ghost 2 p_b - p: the face value is the opening pressure p_b
            if (ax, end) in pb:
                pp = pp.at[(slice(None),) * ax + (i,)].add(2.0 * pb[(ax, end)])
        wl, wr = _cut(gp, ax, 0, -1) * _cut(wp, ax, 1, 0), _cut(gp, ax, 1, 0) * _cut(wp, ax, 0, -1)
        pf = (_cut(pp, ax, 0, -1) * wl + _cut(pp, ax, 1, 0) * wr) / jnp.where(wl + wr > 0, wl + wr, 1.0)
        u.append(g * (u_hat[ax] - dt * jnp.diff(pf, axis=ax) / _r(w[ax], ax) / rho))
    u = jnp.stack(u)
    vol = _volume(w)
    mass = jnp.max(g * jnp.abs(_divergence(F, w) + drho_dt))  # residual of the discrete continuity equation
    pr1 = gas(T)
    mach2 = jnp.sum(u**2, 0) * pr1["rho"] / (5.0 / 3.0 * gas.pressure)  # against the frozen monatomic sound speed
    mach = jnp.where(mach2 > 0, jnp.sqrt(jnp.where(mach2 > 0, mach2, 1.0)), 0.0)  # cells at rest (the rods) keep reverse derivatives finite
    rad_stiff = -4 * jnp.pi * cfg.radiation_scale * (gas(s.T + 50.0)["nec"] - pr["nec"]) / 50.0 / (rho * pr["cp"])  # d(rate)/dT
    mon = dict(energy=jnp.sum(g * sum(terms.values()) * vol) / jnp.sum(g * terms["joule"] * vol), dt=dt, t_max=jnp.max(g * T), t_rod=jnp.max((1 - g) * T), u_max=jnp.max(jnp.abs(u)), volts=em["volts_axis"] if cfg.cathode == "plane" else em["volts"],
               change=jnp.max(jnp.abs(T - s.T)), pcg_phi=em["pcg"], pcg_p=iterations, pcg_phi_status=em.get("pcg_status", jnp.asarray(CONVERGED, dtype=jnp.int32)), pcg_p_status=status,
               t_min=jnp.min(jnp.where(g > 0, T, jnp.inf)), rho_min=jnp.min(jnp.where(g > 0, pr1["rho"], jnp.inf)), mach=jnp.max(g * mach), where=_argmax(g * mach) * 1.0, where_dT=_argmax(g * jnp.abs(T - s.T)) * 1.0,
               cfl_u=dt * jnp.max(g * speed), cfl_visc=dt * jnp.max(g * inv_d2 * pr["mu"] / rho), dtT_ratio=jnp.max(g * dt_T) / dt, dt_ratio=dt / dt_flow, mass=mass, drho_dt=jnp.max(jnp.abs(drho_dt)),
               capped=jnp.sum(g * (jnp.abs(T - s.T) > 0.999 * cfg.dT_max)) * 1.0, src_rad=jnp.max(g * dt_T * jnp.maximum(-rad_stiff, 0.0)),
               src_joule=jnp.max(g * dt_T * jnp.maximum(stiff, 0.0)))
    for k, cells in enumerate(geo["axis_cells"]):  # per electrode: axis voltage and pressure under the tip, largest downward speed on its axis
        mon.update({f"volts_{k}": -_pick(em["phi"], cells[0]), f"p_tip_{k}": _pick(p, cells[0]), f"jet_{k}": jnp.max(-_pick(u[2], cells))})
    if cfg.cathode == "thermionic":
        mon.update({f"attach_{k}": v for k, v in enumerate(attachment(cfg, geo, em["Jf"]))}, rod_residual=em["rod_residual"])
    if cfg.sheath:
        mon.update({f"sheath_{k}": v for k, v in enumerate(attachment(cfg, geo, em["Jf"], em["layer"]))})
        mon.update(layer_residual=em["layer_residual"], layer_gap=em["layer_gap"])  # distance from the layer law; W given to the electrons beyond it
    for f, iz in zip((25, 50, 75), geo["planes"]):  # downward axial momentum flux int rho w^2 (w < 0) dA, N
        wz = u[2][:, :, iz]
        mon[f"thrust_{f}"] = jnp.sum(pr1["rho"][:, :, iz] * wz**2 * (wz < 0) * geo["area"])
    iz = geo["planes"][1]
    for k, sec in enumerate(geo["sectors"]):  # largest downward speed at mid-height in each electrode's sector
        mon[f"jet_sector_{k}"] = jnp.max(-u[2][:, :, iz] * sec)
    return State(T, u, F, p, em.get("phi_next", em["phi"])), mon


def advance(cfg: Arc, geo, s: State, n: int):
    """n field updates, each followed by cfg.em_every flow steps, in one compiled loop; monitors of the last step, and as
    pcg_phi_peak and pcg_p_peak the most iterations that any solve of the n updates took."""
    def block(s, _):
        em = fields(cfg, geo, s.T, s.phi)
        s, mon = jax.lax.scan(lambda s, _: step(cfg, geo, s, em), s, None, length=cfg.em_every)
        return s, {**{k: v[-1] for k, v in mon.items()}, "time": jnp.sum(mon["dt"]), **{f"{k}_peak": jnp.max(mon[k]) for k in ("pcg_phi", "pcg_p")}}
    s, mon = jax.lax.scan(block, s, None, length=n)
    return _whole(cfg, s), {**{k: jnp.max(v) if k.endswith("_peak") else v[-1] for k, v in mon.items()}, "time": jnp.sum(mon["time"])}  # time: (pseudo-)time of all n updates, s


advance = _jit(advance, static_argnums=(0, 3))
_step = _jit(step, static_argnums=0)


@_placed
def anode_maps(cfg: Arc, geo, s: State, em, pr):
    """Anode-plane maps as NumPy arrays: current density leaving the anode (A/m^2; electrons enter where it is positive),
    electron and conduction heat fluxes (W/m^2), pressure and gas temperature in the first cell."""
    jz = np.asarray(em["Jf"][2][:, :, 0])
    T0 = np.asarray(s.T[:, :, 0])
    return dict(jz=jz, q_electron=np.abs(jz) * (cfg.work_function + cfg.electron_enthalpy * 2.5 * KB * T0 / QE), pressure=np.asarray(s.p[:, :, 0]), T=T0,
                q_conduction=np.asarray(2 * _wall_mean(geo, pr, s.T)[:, :, 0] * (s.T[:, :, 0] - geo["anode_T"][:, :, 0]) / widths(cfg)[2][0]))


@_placed
def diagnostics(cfg: Arc, geo, s: State):
    """Fields, anode-plane maps and integral balances of a state, as NumPy arrays and floats."""
    w, g = widths(cfg), geo["gasmask"]
    vol, area = _volume(w), np.outer(w[0], w[1])
    em, pr = fields(cfg, geo, s.T, s.phi), geo["gas"](s.T)
    terms = energy_terms(cfg, geo, s.T, s.F, em, pr)
    mon = _step(cfg, geo, s, em)[1]  # max |div F + d(rho)/dt| of one further step: the continuity residual
    a = anode_maps(cfg, geo, s, em, pr)
    jz, q_cond, q_electron = a["jz"], a["q_conduction"], a["q_electron"]
    power = np.asarray(4 * np.pi * cfg.radiation_scale * pr["nec"] * g) * vol  # W per cell, optically thin
    hot = np.argwhere(power > 1e-6 * power.max())
    X, Y = np.meshgrid(geo["x"], geo["y"], indexing="ij")
    q_rad = np.zeros_like(X)
    for c in np.array_split(hot, max(1, len(hot) // 2000)):  # view factor of each emitting cell onto the anode plane
        dist3 = ((X[..., None] - geo["x"][c[:, 0]]) ** 2 + (Y[..., None] - geo["y"][c[:, 1]]) ** 2 + geo["z"][c[:, 2]] ** 2) ** 1.5
        q_rad += np.sum(power[c[:, 0], c[:, 1], c[:, 2]] * geo["z"][c[:, 2]] / (4 * np.pi * dist3), -1)
    out = dict(
        T=s.T, u=s.u, p=s.p, phi=em["phi"], J=em["J"], B=em["B"], x=geo["x"], y=geo["y"], z=geo["z"], solid=1 - g,
        anode_jz=jz, anode_q_electron=q_electron, anode_q_conduction=q_cond, anode_q_radiation=q_rad,
        anode_shear=jnp.stack([2 * pr["mu"][:, :, 0] * s.u[i][:, :, 0] / w[2][0] for i in range(2)]), anode_pressure=s.p[:, :, 0],
        emission_top_view=jnp.sum(pr["nec"] * g * _r(w[2], 2), axis=2),
    )
    watts = {k: float(jnp.sum(v * g * vol)) for k, v in terms.items()}
    pts = np.stack(np.meshgrid(geo["x"], geo["y"], geo["z"], indexing="ij"), -1)
    gas_cells, tips = np.asarray(g) > 0, np.array(cfg.tips)
    dist = np.where(gas_cells, np.min([np.linalg.norm(pts - t, axis=-1) for t in tips], axis=0), np.inf)
    near_tip = dist <= max(5e-4, dist.min())  # gas within 0.5 mm of a tip, or the nearest gas cell on a coarse grid
    hottest = np.unravel_index(np.argmax(np.asarray(g * s.T)), g.shape)
    cathode = {f"cathode_{k}": float(v) for k, v in cathode_surface(cfg, geo, s.T, em["Jf"], em["layer"])[1].items()} if cfg.cathode == "thermionic" else {}
    if cathode:  # heat conducted from the gas into the tungsten, W: what an insulated surface would leave in the gas
        k = jnp.where(g > 0, pr["k"], 174.0 * (s.T / 300.0) ** -0.28)
        kept = _diffusion(s.T, k, w, geo["anode_T"], g, pr["kint"], True, wall=_wall_mean(geo, pr, s.T))
        cathode["cathode_conduction"] = float(jnp.sum((kept - terms["conduction"]) * g * vol))
        # rms distance from the rod axis of the current crossing the cathode surface, m
        cathode["cathode_attachment_radius"] = float(np.sqrt(cathode.pop("cathode_radius2") / cathode["cathode_current"]))
    scal = dict(
        current_anode=float(np.sum(jz * area)), volts=float(em["volts"]),
        volts_max=float(-jnp.min(em["phi"])), t_max=float(jnp.max(g * s.T)), u_max=float(jnp.max(jnp.abs(s.u))),
        w_min=float(jnp.min(s.u[2])), p_max=float(jnp.max(g * s.p)), p_anode_max=float(jnp.max(s.p[:, :, 0])),
        p_tip_max=float(np.max(np.asarray(s.p)[near_tip])), t_max_from_tip=float(np.min(np.linalg.norm(pts[hottest] - tips, axis=-1))),
        jz_anode_max=float(np.max(np.abs(jz))), q_anode_max=float(np.max(q_electron + q_cond + q_rad)),
        anode_power_electron=float(np.sum(q_electron * area)), anode_power_conduction=float(np.sum(q_cond * area)),
        anode_power_radiation=float(np.sum(q_rad * area)), joule_total=float(jnp.sum(em["joule"] * vol)),
        mass_residual=float(mon["mass"]), mass_rate_max=float(mon["drho_dt"]), t_cathode_max=float(jnp.max((1 - g) * s.T)), **cathode,
        **{f"power_{k}": v for k, v in watts.items()}, power_residual=float(sum(watts.values())),
        electrodes=scalings(cfg, geo, s, em, pr),
    )
    scal["p_tip"], scal["volts_axis"] = scal["electrodes"][0]["p_tip_axis"], scal["electrodes"][0]["volts_axis"]
    # u_max is the largest speed anywhere (it can be hot gas rising on the axis or leaving through a boundary); the jet
    # speed is the largest downward speed on an electrode axis; the rest are reported apart
    u = np.asarray(s.u)
    open_faces = np.concatenate([np.abs(u[:, i]).ravel() for i in (0, -1)] + [np.abs(u[:, :, i]).ravel() for i in (0, -1)] + [np.abs(u[:, :, :, -1]).ravel()])
    scal.update(u_jet=max(r["jet_speed_down"] for r in scal["electrodes"]), w_up_max=float(np.max(u[2] * np.asarray(g))), u_open_faces_max=float(open_faces.max()))
    return {k: np.asarray(v) for k, v in out.items()}, scal


def scalings(cfg: Arc, geo, s: State, em, pr):
    """Per electrode, the integral measures that simple scalings predict; a list of dicts in SI units.

    The column of an electrode is the set of cells nearest its tip in plan view. Heights are fractions of the tip
    height; "axis" is the straight continuation of the rod. Listed: jet momentum flux through the plane, current
    density and temperature on the axis, at 25, 50 and 75 %; at mid-height the radius of the 10 kK isotherm (from its
    area) and the electric field on the axis; the largest downward mass flow inside the 10 kK isotherm; the net
    Lorentz force on the column below the tip, lateral components; the centroid of the axial current just below the
    tip and on the anode, and its displacement."""
    w, x, y, z = widths(cfg), geo["x"], geo["y"], geo["z"]
    X, Y = np.meshgrid(x, y, indexing="ij")
    area, vol, gas = np.outer(w[0], w[1]), _volume(w), np.asarray(geo["gasmask"])
    T, u, J, phi, rho = np.asarray(s.T), np.asarray(s.u), np.asarray(em["J"]), np.asarray(em["phi"]), np.asarray(pr["rho"])
    force = np.cross(J, np.asarray(em["B"]), axis=0)
    tips = np.array(cfg.tips)
    owner = np.argmin([(X - t[0]) ** 2 + (Y - t[1]) ** 2 for t in tips], axis=0)
    rows = []
    for k, (tip, axis, current) in enumerate(zip(tips, np.array(cfg.axes), cfg.currents)):
        axis, sector = axis / np.linalg.norm(axis), owner == k
        row = dict(current=current)

        def on_axis(iz):
            p = tip - axis * (tip[2] - z[iz]) / axis[2]
            return np.argmin(np.abs(x - p[0])), np.argmin(np.abs(y - p[1]))
        for f in (0.25, 0.5, 0.75):
            iz = np.argmin(np.abs(z - f * tip[2]))
            ix, iy = on_axis(iz)
            row[f"momentum_flux_{f}"] = float(np.sum(rho[:, :, iz] * u[2, :, :, iz] ** 2 * area * sector))
            row[f"j_axis_{f}"], row[f"t_axis_{f}"] = float(np.linalg.norm(J[:, ix, iy, iz])), float(T[ix, iy, iz])
        iz = np.argmin(np.abs(z - 0.5 * tip[2]))
        ix, iy = on_axis(iz)
        row["radius_10kK_mid"] = float(np.sqrt(np.sum(area * sector * (T[:, :, iz] > 1e4)) / np.pi))
        row["e_field_mid"] = float(np.hypot(np.hypot((phi[ix + 1, iy, iz] - phi[ix - 1, iy, iz]) / (x[ix + 1] - x[ix - 1]),
                                                     (phi[ix, iy + 1, iz] - phi[ix, iy - 1, iz]) / (y[iy + 1] - y[iy - 1])),
                                            (phi[ix, iy, iz + 1] - phi[ix, iy, iz - 1]) / (z[iz + 1] - z[iz - 1])))
        below = z < tip[2]
        hot = (T > 1e4) * sector[:, :, None] * gas
        row["mass_flow_10kK"] = float(np.max(np.sum(rho * np.maximum(-u[2], 0.0) * hot * area[:, :, None], axis=(0, 1))[below]))
        line = [on_axis(iz) + (iz,) for iz in np.where(below)[0]]  # the rod axis continued from the tip to the anode
        row["jet_speed_down"] = float(max(-u[2][c] for c in line))  # largest downward speed on that line
        row["lorentz_lateral"] = [float(np.sum((force[i] * vol * sector[:, :, None])[:, :, below])) for i in range(2)]
        top = np.where(below)[0][-1]
        ix, iy = on_axis(top)  # the cell on the rod axis just under the tip plane: Hsu's phi_D and p_cathode are read there
        row["volts_axis"], row["p_tip_axis"] = float(-phi[ix, iy, top]), float(np.asarray(s.p)[ix, iy, top])
        centroids = []
        for jz in (J[2, :, :, top], np.asarray(em["Jf"][2][:, :, 0])):
            wgt = jz * area * sector
            centroids.append([float(np.sum(wgt * X) / np.sum(wgt)), float(np.sum(wgt * Y) / np.sum(wgt))])
        row["centroid_tip"], row["centroid_anode"] = centroids
        row["displacement"] = [centroids[1][i] - centroids[0][i] for i in range(2)]
        rows.append(row)
    return rows


def solve(cfg: Arc, steps=20000, chunk=50, tol=5e6, drift=20.0, min_time=5e-4, state=None, log=print, energy_tol=0.02, mean_tol=0.02,
          history=None, samples=None, checkpoint=None):
    """March up to `steps` field updates in chunks of `chunk`; returns the state, geometry, history and statistics.

    With `cfg.local_time` (pseudo-time to a steady state) it stops once `min_time` seconds of pseudo-time have passed, T
    changes by less than `tol` kelvin per second, the peak gas and cathode temperatures, peak speed and voltage each drift
    by less than the fraction `drift` per second, and the volume energy balance closes to `energy_tol` of the Joule power;
    the statistics are None. Time-accurate (`local_time=False`), it samples the monitors after each chunk and the anode maps every 50 updates,
    and stops once the record is statistically stationary (see stationary()); the statistics are the mean and rms of the
    samples in the second half of the record. A restart passes the `state`, `history` and `samples` of an earlier call;
    `checkpoint(s, history, samples)` is called after every chunk (it decides itself when to write)."""
    geo = setup(cfg)
    s = initial(geo) if state is None else state
    history, samples = list(history or []), list(samples or [])
    for done in range(len(history) * chunk + chunk, max(steps, chunk) + 1, chunk):  # at least one record
        s, mon = advance(cfg, geo, s, chunk)
        history.append({k: float(v) for k, v in mon.items()})
        h = history[-1]
        h["solver_capped"] = float(max(h["pcg_phi_peak"], h["pcg_p_peak"]) >= cfg.pcg_steps)
        if log:
            log(f"{done:7d} " + " ".join(f"{k}={v:.4g}" for k, v in h.items()), flush=True)
            if h["solver_capped"]:
                log(f"warning: a pressure or potential solve reached its {cfg.pcg_steps}-iteration cap", flush=True)
        try:
            check(cfg, geo, s, h, done)
        except Diverged as e:
            e.history = history
            raise
        if cfg.local_time:
            h["stop"] = float(stop_met(history, cfg, chunk, tol, drift, min_time, energy_tol))
        else:
            if done % 50 == 0:  # anode maps every 50 field updates (memory), monitors every chunk
                samples.append((len(history), anode_maps(cfg, geo, s, fields(cfg, geo, s.T, s.phi), geo["gas"](s.T))))
            h["stop"] = float(stationary(history, cfg, chunk, min_time, mean_tol, energy_tol))
        if checkpoint:
            checkpoint(s, history, samples)
        if h["stop"]:
            break
    return s, geo, history, None if cfg.local_time else statistics(history, samples, cfg, chunk)


def sweep(run, cases, devices=None):
    """[run(case) for case in cases], side by side: one case at a time on each of `devices` (default: this process's).

    The cases are independent. Each is an ordinary call of `run`, with its own mesh, stop test and solver iterations, and
    a device takes its next case when the arrays returned by the last one are ready. The first error in the order of the
    cases is raised; other cases may have run by then.

    They run in threads, so take derivatives inside `run` (jax.value_and_grad there) and call sweep() outside jax.jit and
    jax.grad; contexts such as jax.disable_jit do not reach them. A function under jax.jit follows the device of its case.
    One compiled beforehand (.lower().compile()), one placed explicitly, or an array committed to a device does not."""
    devices = jax.local_devices() if devices is None else list(devices)
    if not devices:
        raise ValueError("sweep needs at least one device")
    free = SimpleQueue()
    for d in devices:
        free.put(d)

    def one(case):
        d = free.get()
        try:
            with jax.default_device(d):
                return jax.block_until_ready(run(case))
        finally:
            free.put(d)
    with ThreadPoolExecutor(len(devices)) as pool:
        return list(pool.map(one, cases))


def _window(history):
    return slice(len(history) // 2, len(history))


def stationary(history, cfg, chunk=50, min_time=5e-4, mean_tol=0.02, energy_tol=0.02):
    """Time-accurate stop test (batch means): after `min_time` seconds, over the second half of the record, the means of
    the voltage, peak temperature and peak speed in its two halves agree to `mean_tol` of the mean, and the mean energy
    residual (heat stored) is below `energy_tol` of the Joule power."""
    win = history[_window(history)]
    if sum(r["time"] for r in history) < min_time or len(win) < 4:
        return False
    a, b = win[: len(win) // 2], win[len(win) // 2:]
    mean = lambda rows, k: np.mean([r[k] for r in rows])
    return all(abs(mean(a, k) - mean(b, k)) < mean_tol * abs(mean(win, k)) for k in ("volts", "t_max", "u_max")) and abs(mean(win, "energy")) < energy_tol


def statistics(history, samples, cfg, chunk):
    """Mean and rms deviation of the monitors and anode maps over the second half of a time-accurate record, and for the
    per-electrode voltages the frequency of the largest peak of their spectrum (Hz; resampled on a uniform time grid)."""
    win = _window(history)
    out = {k: dict(mean=float(np.mean(v)), rms=float(np.std(v))) for k in history[0] for v in [[r[k] for r in history[win]]]}
    t = np.cumsum([r["time"] for r in history])[win]
    for k in (k for k in history[0] if k.startswith("volts_")):
        tt = np.linspace(t[0], t[-1], len(t))
        v = np.interp(tt, t, [r[k] for r in history[win]])
        power = np.abs(np.fft.rfft(v - v.mean())) ** 2
        out[k]["peak_hz"] = float(np.fft.rfftfreq(len(tt), tt[1] - tt[0])[1 + np.argmax(power[1:])]) if len(tt) > 3 else float("nan")
    kept = [m for i, m in samples if i > win.start]
    maps = {k: np.array([m[k] for m in kept]) for k in kept[0]} if kept else {}  # none in a run shorter than 50 updates
    return dict(monitors=out, updates=[win.start, len(history)], maps={k: dict(mean=v.mean(0), rms=v.std(0)) for k, v in maps.items()})


def stop_met(history, cfg, chunk=50, tol=5e6, drift=20.0, min_time=5e-4, energy_tol=0.02):
    """The stop test of solve() on the last record of `history` (also for runs whose json predates the `stop` flag)."""
    h, span = history[-1], history[-1]["dt"] * chunk * cfg.em_every
    steady = len(history) > 1 and all(abs(h[k] - history[-2][k]) < drift * span * abs(h[k]) for k in ("t_max", "u_max", "volts", "t_rod"))
    elapsed = sum(r["dt"] for r in history) * chunk * cfg.em_every
    return elapsed >= min_time and steady and (cfg.local_time or h["change"] < tol * h["dt"]) and abs(h["energy"]) < energy_tol


class Diverged(RuntimeError):
    """The march left the range where the model is defined; the message names the field update and the cell."""


def check(cfg, geo, s: State, h, done):
    """Raise Diverged on a non-finite field, a gas temperature at either end of the property table (the clip would
    otherwise hide it; the lower end only where it is below every boundary temperature) or a Mach number of 1 or more, where the low-Mach (pressure projection) formulation does not apply."""
    gas, g, T = geo["gas"], np.asarray(geo["gasmask"]) > 0, np.asarray(s.T)
    bad = {f"non-finite {k}": ~np.isfinite(np.asarray(v).reshape((-1,) + T.shape)).any(0) for k, v in s._asdict().items() if k != "F"}
    floor = gas.t0 if gas.t0 < min(cfg.t_ambient, float(np.min(geo["anode_T"]))) else -np.inf  # 300 K can be a boundary value
    bad["T at an end of the property table"] = g & ((T <= floor) | (T >= gas.t0 + gas.dt * (gas.table.shape[0] - 1)))
    bad["Mach number >= 1"] = np.isin(np.arange(T.size), [int(h["where"])] if not h["mach"] < 1.0 else []).reshape(T.shape)
    for k, v in bad.items():
        if v.any():
            i = tuple(int(c) for c in np.argwhere(v)[0])
            raise Diverged(f"field update {done}: {k} at cell {i}, (x, y, z) = ({geo['x'][i[0]]:.4g}, {geo['y'][i[1]]:.4g}, {geo['z'][i[2]]:.4g}) m; "
                           f"T_max {h['t_max']:.4g} K, u_max {h['u_max']:.4g} m/s, Mach {h['mach']:.3g}")


def summary(history, cfg, steps, chunk=50):
    """Convergence record of a run: whether the stop test was met or the run ended at the update cap, final residuals, and
    for each monitor over the last third of the run whether it moved monotonically or oscillated (direction reversals in
    more than half of the intervals) and its relative range."""
    last = history[max(0, len(history) - max(3, len(history) // 3)):]
    out = dict(mode="pseudo-time" if cfg.local_time else "time-accurate", converged=bool(history[-1].get("stop")), at_update_cap=len(history) * chunk >= steps and not history[-1].get("stop"),
               field_updates=len(history) * chunk, energy_residual=history[-1]["energy"], last_change_K=history[-1]["change"],
               solver_capped_records=int(sum(h["solver_capped"] for h in history)), max_pcg_phi=max(h.get("pcg_phi_peak", h["pcg_phi"]) for h in history),
               max_pcg_p=max(h.get("pcg_p_peak", h["pcg_p"]) for h in history), max_mach=max(h["mach"] for h in history))
    for k in ("volts", "t_max", "u_max", "energy"):
        d = np.diff([h[k] for h in last])
        flips = int(np.sum(np.sign(d[1:]) * np.sign(d[:-1]) < 0))
        out[k] = dict(monotone=flips == 0, oscillating=flips > len(d) // 2, range=float(np.ptp([h[k] for h in last]) / max(abs(last[-1][k]), 1e-300)))
    return out


def save_restart(path, s, history, samples):
    """State, history and anode-map samples of a run, written atomically."""
    keys = sorted(samples[0][1]) if samples else []
    arrays = dict(T=s.T, u=s.u, F0=s.F[0], F1=s.F[1], F2=s.F[2], p=s.p, phi=s.phi, history=np.array(json.dumps(history)),
                  sample_index=np.array([i for i, _ in samples], int), **{f"sample_{k}": np.stack([m[k] for _, m in samples]) for k in keys})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.asarray(v) for k, v in arrays.items()})
    tmp.replace(path)


def load_restart(path):
    """(state, history, samples) from save_restart."""
    d = np.load(path)
    s = State(jnp.asarray(d["T"]), jnp.asarray(d["u"]), (jnp.asarray(d["F0"]), jnp.asarray(d["F1"]), jnp.asarray(d["F2"])), jnp.asarray(d["p"]), jnp.asarray(d["phi"]))
    keys = [k[7:] for k in d.files if k.startswith("sample_") and k != "sample_index"]
    samples = [(int(i), {k: d["sample_" + k][n] for k in keys}) for n, i in enumerate(d["sample_index"])]
    return s, json.loads(str(d["history"])), samples


def resume(cfg, path):
    """Initial state for `cfg` interpolated from the fields of an earlier run (its fields.npz)."""
    d, geo = np.load(path), setup(cfg)
    pts = np.stack(np.meshgrid(geo["x"], geo["y"], geo["z"], indexing="ij"), -1)
    put = lambda f: RegularGridInterpolator((d["x"], d["y"], d["z"]), f, bounds_error=False, fill_value=None)(pts)
    g, s = np.asarray(geo["gasmask"]), initial(geo)
    T = np.where(g > 0, np.clip(put(d["T"]), 300.0, 30000.0), cfg.t_cathode)
    return State(jnp.asarray(T), jnp.asarray(np.stack([g * put(d["u"][i]) for i in range(3)])), s.F, jnp.asarray(put(d["p"])), jnp.asarray(put(d["phi"])))


# Derivatives. Continuous inputs are passed as a dict `par` of traced values: with_par() returns a stand-in for the Arc
# whose attributes are taken from `par`, and the geometry at `par`, linear about the values of linearise(). Limiters,
# clips and table ends give subgradients; argmax monitors and integer settings (em_every, cathode) are not differentiable.
class _Par:
    def __init__(self, cfg, par):
        self._cfg, self._par = cfg, par

    def __getattr__(self, k):
        return self._par[k] if k in self._par else getattr(self._cfg, k)

    def __hash__(self):
        return hash(self._cfg)

    def __eq__(self, other):
        return self._cfg == getattr(other, "_cfg", other)


def _nested(v):
    return float(v) if v.ndim == 0 else tuple(_nested(x) for x in v)


def linearise(cfg: Arc, par, h=1e-6):
    """setup(cfg) and the derivative of its float arrays with respect to each entry of `par` (any float or tuple fields of
    Arc: currents, t_anode, j_max, tips, ...), by central differences of setup() with relative step h. Cell masks do not
    move with the tips, so a tip derivative is that of a piecewise smooth geometry (the masks held), not of the mesh;
    nor do the positions along each rod that rod_length uses."""
    geo, dgeo = setup(cfg), {}
    flat = lambda g: {(k, q): v for k, d in g.items() for q, v in (d.items() if isinstance(d, dict) else [(None, d)])}  # one level of dicts: the layer tables
    keys = [k for k, v in flat(geo).items() if isinstance(v, jax.Array) and v.dtype == jnp.float64]
    for k, v in par.items():
        v, d = np.asarray(v, float), {g: [] for g in keys}
        for i in np.ndindex(v.shape):
            e, dv = h * (abs(v[i]) or 1.0), np.zeros_like(v)
            dv[i] = e
            pm = [flat(setup(replace(cfg, **{k: _nested(v + sgn * dv)}))) for sgn in (1, -1)]
            for g in keys:
                d[g].append((pm[0][g] - pm[1][g]) / (2 * e))
        dgeo[k] = {g: jnp.stack(a).reshape(v.shape + a[0].shape) for g, a in d.items() if any(jnp.any(x != 0) for x in a)}
    return geo, ({k: jnp.asarray(v, jnp.float64) for k, v in par.items()}, dgeo)


def with_par(cfg, geo, lin, par):
    """(cfg, geo) at the traced values `par`: attributes from par, geometry from the linearisation `lin` of linearise()."""
    par0, dgeo = lin
    geo = dict(geo)
    for k, d in dgeo.items():
        dp = jnp.asarray(par[k]) - par0[k]
        for (g, q), v in d.items():
            if q is None:
                geo[g] = geo[g] + jnp.tensordot(dp, v, dp.ndim)
            else:
                geo[g] = dict(geo[g], **{q: geo[g][q] + jnp.tensordot(dp, v, dp.ndim)})
    return _Par(cfg, par), geo


@_placed
def block(cfg, geo, s: State):
    """One field update and its cfg.em_every steps: the map whose fixed point is a steady state."""
    em = fields(cfg, geo, s.T, s.phi)
    flow = jax.checkpoint(lambda s: step(cfg, geo, s, em)[0])  # reverse mode keeps the em_every states, not each step's internals
    return _whole(cfg, jax.lax.scan(lambda s, _: (flow(s), None), s, None, length=cfg.em_every)[0])


def _solve_adjoint(gt, b, rtol, max_iter, method, restart):
    """lambda with lambda - gt(lambda) = b, and the number of calls of gt; RuntimeError where ``sensitivity`` says so.
    Entries of lambda below the smallest normal number (2e-308 in double precision) are rounded, which can exceed ``rtol``."""
    if not np.isfinite(b).all():
        raise RuntimeError("the right-hand side of the adjoint solve, the gradient of the objective in the state, is not finite")
    count, tiny = [0], np.finfo(b.dtype).tiny
    # by a power of two, so that the largest entry is between 1 and 2: the squares in the norms of a tiny or huge b would underflow
    # or overflow
    exponent = int(np.frexp(np.abs(b).max(initial=0.0))[1]) - 1 if b.any() else 0
    b = np.ldexp(b, -exponent)

    def g(v):
        count[0] += 1
        return gt(v)
    if method == "fixed":
        following, residual = b, np.inf
        while True:  # the residual is that of lam itself; below the limit, a small one has to be confirmed by that of the next iterate
            lam, previous = following, residual
            following = g(lam) + b
            scale = np.linalg.norm(following)
            residual = np.linalg.norm(following - lam) / max(scale, tiny) if np.isfinite(scale) else np.nan
            if not np.isfinite(residual) or max(previous, residual) <= rtol or count[0] > max_iter:
                break
        failed, cost, advice = not residual <= rtol, f"{count[0]} block vjps", "raise max_iter, or use method='gmres'"
    else:
        import scipy.sparse.linalg as sla
        op = sla.LinearOperator((b.size, b.size), matvec=lambda v: v - g(v), dtype=b.dtype)
        lam, info = sla.gmres(op, b, rtol=rtol, restart=restart, maxiter=max_iter // restart + 1)
        failed, cost, advice = info != 0 or not np.isfinite(lam).all(), f"{count[0]} block vjps and one more for this residual", "raise restart, then max_iter"
        residual = np.linalg.norm(b - lam + g(lam)) / max(np.linalg.norm(b), tiny) if failed else 0.0
    if failed:
        what = f"stopped at a relative residual of {residual:.1e}, above rtol = {rtol:.1e}," if np.isfinite(residual) else "gave a value that is not finite"
        raise RuntimeError(f"the adjoint solve ({method}) {what} after {cost} (max_iter = {max_iter}, restart = {restart}): {advice}")
    with np.errstate(over="ignore"):
        lam = np.ldexp(lam, exponent)
    if not np.isfinite(lam).all():
        raise RuntimeError(f"the adjoint solve ({method}) converged to a value that is not finite: too large for {lam.dtype}")
    return lam, count[0]


def sensitivity(cfg: Arc, geo, lin, s: State, objective, par, rtol=1e-6, max_iter=2000, method="gmres", restart=200):
    """d objective(cfg, geo, s) / d par at a steady state s = G(s, par) of block(): J_par + G_par^T lambda with
    (I - G_s^T) lambda = J_s, by GMRES restarted after `restart` vectors (scipy) or, with method="fixed", the fixed point lambda <- G_s^T lambda
    + J_s, which converges only as fast as the march did. Memory is one vjp of one block. Returns (gradient,
    adjoint iterations = block vjps). The gradient is as accurate as the steady state is tight. Raises RuntimeError if the
    adjoint solve does not reach `rtol` within its limit or is not finite. The limit is about `max_iter` vjps, in whole restarts
    for GMRES and with one more to check the result for "fixed". The residual is that of the returned lambda, relative to the
    right-hand side for GMRES and to the next iterate for "fixed"."""
    from jax.flatten_util import ravel_pytree
    if cfg.devices > 1:  # this adjoint runs on one device: split, the XLA of JAX 0.4.38 cannot compile its vjp
        cfg = replace(cfg, devices=1)
        geo, lin, s, par = jax.tree.map(lambda a: jnp.asarray(np.asarray(a)) if isinstance(a, jax.Array) else a, (geo, lin, s, par))
    J = lambda s, par: objective(*with_par(cfg, geo, lin, par), s)
    j_s, j_p = jax.grad(J, argnums=(0, 1))(s, par)
    _, vjp = jax.vjp(lambda s, par: block(*with_par(cfg, geo, lin, par), s), s, par)
    b, unravel = ravel_pytree(j_s)
    vjp_s = jax.jit(lambda v: vjp(v)[0])
    gt = lambda v: np.asarray(ravel_pytree(vjp_s(unravel(jnp.asarray(v))))[0])  # G_s^T v on flat vectors
    lam, count = _solve_adjoint(gt, np.asarray(b), rtol, max_iter, method, restart)
    g_p = jax.jit(lambda v: vjp(v)[1])(unravel(jnp.asarray(lam)))
    return jax.tree.map(jnp.add, j_p, g_p), count


def window_gradient(cfg: Arc, geo, lin, s: State, objective, par, n):
    """Gradient of objective(cfg, geo, s_n) with respect to par after n blocks from s, by reverse mode with each block
    recomputed (jax.checkpoint), so memory is n states and one block. For the oscillating time-accurate furnace this is the
    sensitivity of a finite window: meaningful only averaged over whole periods of an established cycle; chaotic records
    would need shadowing methods (not implemented)."""
    geo, lin, s, par = _place(cfg, (geo, lin, s, par))

    def run(par):
        c, g = with_par(cfg, geo, lin, par)
        return objective(c, g, jax.lax.scan(lambda s, _: (jax.checkpoint(lambda s: block(c, g, s))(s), None), s, None, length=n)[0])
    return jax.jit(jax.value_and_grad(run))(par)
