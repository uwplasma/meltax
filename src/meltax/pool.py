"""Arc-melted button on a water-cooled copper hearth: heat balance and 3-D melt-pool flow.

SI units throughout. ``heat_balance`` is the one-dimensional steady balance. ``Pool`` solves, on a
uniform Cartesian grid holding a cylindrical button, the enthalpy equation with melting, the
incompressible momentum equation with buoyancy, Marangoni stress and the Lorentz force J x B
(J from the potential problem, B from all currents by Biot-Savart), and a passive tracer.
Advection uses the Koren limiter with SSP-RK3; the solid is held by Darcy damping
(Voller & Prakash 1987) and an incremental-pressure projection on face velocities.
"""
import warnings
from functools import lru_cache, partial
from os import PathLike

import jax
import jax.numpy as jnp
from jax.scipy.ndimage import map_coordinates
import numpy as np
from scipy.interpolate import RegularGridInterpolator, interp1d
from solvax import fast_diagonal, flux_form_operator

from . import metal as M
from . import surface as FS
from .surface import zsolve

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------- zeroth-order balance
def captured_fraction(R, r_foot, sigma, n=400):
    """Fraction of a unit Gaussian of radius ``sigma`` centred ``r_foot`` off axis that lands on r < R."""
    x = (np.arange(n) + 0.5) * 2 * R / n - R
    X, Y = np.meshgrid(x, x, indexing="ij")
    w = np.exp(-((X - r_foot) ** 2 + Y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    return float(w[X**2 + Y**2 <= R**2].sum() * (2 * R / n) ** 2)


EXTRA_KEYS = {"gravity", "h_liquid", "sulphur", "vapour", "R_seat", "lid_view", "T_lid"}  # read with v.get


def _props(over):
    """metal.V with the overrides ``over``; a key that is neither in metal.V nor in EXTRA_KEYS raises."""
    if set(over) - set(M.V) - EXTRA_KEYS:
        raise TypeError(f"unknown properties {sorted(set(over) - set(M.V) - EXTRA_KEYS)}")
    return {**M.V, **over}


@lru_cache(maxsize=64)
def sessile_drop(volume, theta=np.deg2rad(150.0), gamma=None, rho=None, n=400, gravity=None):
    """Static axisymmetric drop of ``volume`` on a flat plate with contact angle ``theta`` (Young-Laplace).

    In units of the capillary length a = sqrt(gamma/(rho g)), with s the arc length from the apex, phi the slope and
    z measured down from the apex: x' = cos phi, z' = sin phi, phi' = 2/b + z - sin(phi)/x (Bashforth-Adams).
    The apex radius b is found from the volume. Returns the contact radius, height, exposed (free) area,
    the radius r(z) of the horizontal section at height z above the plate, and the profile.
    """
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    gamma, rho = M.V["gamma"] if gamma is None else gamma, M.V["rho"] if rho is None else rho
    a = np.sqrt(gamma / (rho * (M.G if gravity is None else gravity)))

    def shape(b):
        rhs = lambda s, y: [np.cos(y[2]), np.sin(y[2]), 2 / b + y[1] - (np.sin(y[2]) / y[0] if y[0] > 1e-12 else 1 / b),
                            np.pi * y[0] ** 2 * np.sin(y[2]), 2 * np.pi * y[0]]
        ev = lambda s, y: y[2] - theta
        ev.terminal = True
        s0 = 1e-6 * min(b, 1.0)
        sol = solve_ivp(rhs, (s0, 400.0), [s0, s0**2 / (2 * b), s0 / b, 0.0, np.pi * s0**2], events=ev, rtol=1e-10, atol=1e-12, max_step=0.05)
        return sol

    vol = lambda b: shape(b).y[3, -1] * a**3
    b = brentq(lambda lb: vol(np.exp(lb)) / volume - 1.0, np.log(1e-3), 200.0, xtol=1e-9)
    sol = shape(np.exp(b))
    x, z = sol.y[0] * a, sol.y[1] * a
    h = z[-1]
    order = np.argsort(h - z)
    r_of_z = interp1d((h - z)[order], x[order], bounds_error=False, fill_value=(x[-1], 0.0))
    return dict(a=a, apex_radius=np.exp(b) * a, contact_radius=x[-1], height=h, area_free=sol.y[4, -1] * a**2, area_contact=np.pi * x[-1] ** 2,
                volume=sol.y[3, -1] * a**3, max_radius=x.max(), r_of_z=r_of_z, x=x, z=h - z)


def heat_balance(R, H, current, nusselt=np.inf, r_foot=2.5e-3, power=None, film=1e-3, side=True, **over):
    """Steady 1-D balance of a button of radius R and height H under total ``current``.

    Arc power eta*V*I, less the part missing the button and surface radiation, crosses a liquid layer
    of conductivity ``nusselt``*k_liq (inf: well mixed), a solid skull and the contact conductance.
    ``power`` replaces eta*V*I by the heat that lands on the button. The side wall radiates at the mean of the
    surface and base temperatures (``side``); evaporation cools the top through an argon film of thickness
    ``film`` (None: no evaporation; 0: the vacuum bound).
    Returns the skull thickness, melt fraction, surface and base temperatures and powers. ``boils`` marks
    a surface temperature above the boiling point, where the balance needs evaporation and is not valid.
    """
    v = _props(over)
    if "emissivity" in over and "emissivity_liquid" not in over:  # one value given: use it for both phases
        v["emissivity_liquid"] = over["emissivity"]
    A, Tm = np.pi * R**2, 0.5 * (v["T_sol"] + v["T_liq"])
    P_in = v["arc_efficiency"] * v["arc_voltage"] * current * captured_fraction(R, r_foot, v["sigma_q"]) if power is None else power
    evap = (lambda T: 0.0) if film is None else (lambda T: M.evaporation(T, film or None)[1])
    Tside = lambda Ts, q: 0.5 * (Ts + min(Ts, v["T_water"] + max(q, 0.0) / v["h_contact"]))
    ks = 0.5 * (v["k_300"] + v["k_sol"])

    def solve(Ts):
        q = (P_in - (float(M.radiation(Ts, v)) + evap(Ts)) * A) / A
        q -= side * float(M.radiation(Tside(Ts, q), v)) * 2 * np.pi * R * H / A
        s = ks * ((Tm - v["T_water"]) / max(q, 1e-9) - 1.0 / v["h_contact"])
        if s >= H:  # no melt: conduction through the whole solid
            return q, H, v["T_water"] + q * (H / ks + 1.0 / v["h_contact"])
        s = max(s, 0.0)
        Tb = max(Tm, v["T_water"] + q / v["h_contact"]) if s == 0 else Tm
        return q, s, Tb + q * (H - s) / (nusselt * v["k_liq"])

    lo, hi = v["T_water"], 1e5
    for _ in range(100):  # bisection on the surface temperature
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if solve(mid)[2] > mid else (lo, mid)
    q, s, _ = solve(lo)
    return dict(skull=s, melt_fraction=1 - s / H, T_surface=lo, T_base=v["T_water"] + q / v["h_contact"], P_in=P_in,
                P_rad=P_in - q * A - evap(lo) * A, P_evap=evap(lo) * A, P_hearth=q * A, q=q, boils=bool(lo > M.T_BOIL))


def drop_balance(volume, power, h_contact, theta=np.deg2rad(150.0), film=1e-3, q_peak=None, a_spot=None, n_spots=4, h_liquid=None, R_seat=0.0, **over):
    """Steady balance of a sessile-drop button (``sessile_drop``) receiving ``power`` W from the arcs.

    The liquid is taken as well mixed. While a skull exists its top is at the solidus and the hearth takes
    (T_sol - T_w)/(s/k_s + 1/h + R_seat) over the contact area through a skull of thickness s, k_s the Kirchhoff mean of
    the solid conductivity between T_w and T_sol (exact for the linear k(T) of metal.py); the skull volume is the drop
    below height s. ``h_contact`` is the solid-contact conductance, ``h_liquid`` (default the same) applies when no skull
    is left and liquid touches the copper; ``R_seat`` is the series resistance of the crucible seat. Without a skull the bulk temperature T rises until the hearth, radiation and evaporation
    from the whole free surface carry ``power``. Under each of ``n_spots`` arcs of radius ``a_spot`` and peak flux
    ``q_peak`` the surface is hotter than the bulk by the thermocapillary boundary-layer estimate
    (q/k) sqrt(alpha a/u_M), u_M = sqrt(|gamma_T| q sqrt(alpha nu)/(mu k)); those spots radiate and evaporate at
    that temperature. ``film`` as in ``metal.evaporation`` (None: no evaporation, 0: vacuum bound).
    """
    v = _props(over)
    if "emissivity" in over and "emissivity_liquid" not in over:  # one value given: use it for both phases
        v["emissivity_liquid"] = over["emissivity"]
    a_spot = v["sigma_q"] if a_spot is None else a_spot  # hot-spot radius: the Gaussian heat-flux radius
    d = sessile_drop(volume, theta, v["gamma"], v["rho"], gravity=v.get("gravity"))
    Ac, Af, H, Tm, Tw = d["area_contact"], d["area_free"], d["height"], v["T_sol"], v["T_water"]
    h_liquid = h_contact if h_liquid is None else h_liquid
    ks = 0.5 * (v["k_300"] + v["k_sol"])
    evap = (lambda T: 0.0) if film is None else (lambda T: float(M.evaporation(T, film or None, species=v.get("vapour"))[1]))
    al = (lambda T: 0.0) if film is None else (lambda T: float(M.evaporation(T, film or None, species=v.get("vapour"))[0]["Al"]))
    dT = 0.0
    if q_peak:
        alpha, nu = v["k_liq"] / (v["rho"] * v["cp_liq"]), v["mu"] / v["rho"]
        uM = np.sqrt(abs(v["dgamma_dT"]) * q_peak * np.sqrt(alpha * nu) / (v["mu"] * v["k_liq"]))
        dT = q_peak / v["k_liq"] * np.sqrt(alpha * a_spot / uM)
    As = min(n_spots * np.pi * a_spot**2, Af)
    flux = lambda T: float(M.radiation(T, v)) + evap(T)
    loss = lambda T: flux(T) * (Af - As) + flux(T + dT) * As
    slab = lambda s: np.pi * float(np.sum(d["r_of_z"](np.linspace(0, s, 400)) ** 2) * s / 400) if s > 0 else 0.0
    P_free = power - loss(Tm)
    s = ks * ((Tm - Tw) * Ac / max(P_free, 1e-9) - 1.0 / h_contact - R_seat)
    if s >= H:
        s, T = H, Tm
    elif s > 0:
        T = Tm
    else:
        lo, hi = Tm, 2e4
        for _ in range(100):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if power - loss(mid) - Ac * (mid - Tw) / (1 / h_liquid + R_seat) > 0 else (lo, mid)
        s, T = 0.0, lo
    P_h = power - loss(T) if s < H else Ac * (Tm - Tw) / (H / ks + 1 / h_contact + R_seat)
    return dict(melt_fraction=1 - slab(min(s, H)) / volume if s < H else 0.0, skull=s, T_bulk=T, T_peak=T + dT, dT_spot=dT, P_in=power,
                P_rad=float(M.radiation(T, v)) * (Af - As) + float(M.radiation(T + dT, v)) * As, P_evap=evap(T) * (Af - As) + evap(T + dT) * As,
                P_hearth=P_h, al_loss_kg_s=al(T) * (Af - As) + al(T + dT) * As, contact_area=Ac, free_area=Af, height=H, contact_radius=d["contact_radius"], boils=bool(T + dT > M.T_BOIL))


# ---------------------------------------------------------------- geometry and fields
def grid(R, H, n=40, margin=1.1, top=1.0, growth=1.3, ny=None):
    """Box of half-width margin*R and height H with n cells across and cells as cubic as H allows.

    ``margin`` below 0.7 puts the whole box inside the cylinder (all cells metal), for slab tests.
    ``top`` > 1 makes the top cell that many times thinner than dx, widths growing downward by ``growth``.
    ``ny`` cells of the same width in y (default n), for quasi-two-dimensional slabs.
    """
    L = margin * R
    dx = 2 * L / n
    w = [dx / top]
    while w[-1] * growth < dx and sum(w) < H:
        w.append(w[-1] * growth)
    w = w + [dx] * max(0, round((H - sum(w)) / dx)) if top > 1 else [dx] * max(4, round(H / dx))
    dz = np.array(w[::-1]) * H / sum(w)
    ny = n if ny is None else ny
    x, y, z = -L + (np.arange(n) + 0.5) * dx, (np.arange(ny) + 0.5 - 0.5 * ny) * dx, np.cumsum(dz) - 0.5 * dz
    X, Y, Z = np.meshgrid(x, y, z, indexing="ij")
    return dict(n=(n, ny, len(dz)), d=(dx, dx, dz), df=(dx, dx, np.diff(z)), x=x, z=z, X=X, Y=Y, Z=Z, R=R, H=H, metal=X**2 + Y**2 <= R**2)


def electrodes(H, n=4, r_tip=6e-3, tilt=35.0, gap=5e-3, rod=0.1, phase=45.0, centred=None, foot=None):
    """Tips ``gap`` above the surface on radius ``r_tip``; the arc continues the rod axis to its foot.

    ``phase`` is the azimuth of the first electrode in degrees; one electrode is vertical on the axis unless
    ``centred`` is False. ``foot`` sets the radius of the ring of feet instead (the tips move to foot + gap tan(tilt));
    the defaults put the feet on a 2.5 mm ring."""
    phi = np.deg2rad(phase) + 2 * np.pi * np.arange(n) / n
    th, r = (np.deg2rad(tilt), r_tip if foot is None else foot + gap * np.tan(np.deg2rad(tilt))) if (n > 1 or centred is False) else (0.0, 0.0)
    ax = np.stack([np.sin(th) * np.cos(phi), np.sin(th) * np.sin(phi), np.full(n, np.cos(th))], -1)
    tip = np.stack([r * np.cos(phi), r * np.sin(phi), np.full(n, H + gap)], -1)
    return dict(tip=tip, foot=tip - ax * gap / np.cos(th), top=tip + rod * ax)


def segment_B(P, a, b):
    """Field per ampere at points P of a straight current from a to b."""
    r1, r2 = P - a, P - b
    n1, n2, c = np.linalg.norm(r1, axis=-1), np.linalg.norm(r2, axis=-1), np.cross(r1, r2)
    return 1e-7 * c * ((n1 + n2) / (n1 * n2 * (n1 * n2 + (r1 * r2).sum(-1))))[..., None]


def biot_savart(J, d):
    """Free-space field of the cell currents J (3, nx, ny, nz) on their own grid, by FFT convolution."""
    n = J.shape[1:]
    s = [np.where(np.arange(2 * k) < k, np.arange(2 * k), np.arange(2 * k) - 2 * k) * h for k, h in zip(n, d)]
    S = np.stack(np.meshgrid(*s, indexing="ij"))
    r3 = (S**2).sum(0) ** 1.5
    r3[0, 0, 0] = np.inf
    Kh = np.fft.rfftn(S / r3, axes=(1, 2, 3))
    Jh = jnp.fft.rfftn(J, s=[2 * k for k in n], axes=(1, 2, 3))
    Bh = jnp.stack([Jh[1] * Kh[2] - Jh[2] * Kh[1], Jh[2] * Kh[0] - Jh[0] * Kh[2], Jh[0] * Kh[1] - Jh[1] * Kh[0]])
    return 1e-7 * np.prod(d) * jnp.fft.irfftn(Bh, s=[2 * k for k in n], axes=(1, 2, 3))[:, : n[0], : n[1], : n[2]]


def anode_maps(path, g, el):
    """Arc-model anode maps (x, y, anode_jz, anode_q_*, and optionally anode_shear, anode_pressure) on the pool top.

    Returns the heat flux (sum of every anode_q_* term), the current density split among the electrodes by nearest
    foot, the shear stress and the arc pressure (zero when absent), the pressure force on the button, and the
    fractions of the arc's anode current and heat that fall inside the button radius. Other keys are ignored.
    The maps of a time-accurate arc run carry time means (``_mean``) and fluctuations (``_rms``) beside the last
    instant: a mean replaces its last instant, and the fluctuations are never used. Such a run writes no mean of
    anode_q_radiation and anode_shear, which stay those of the last instant.
    """
    d = np.load(path) if isinstance(path, (str, PathLike)) else path  # a file or a dict of the same arrays
    keep = [k for k in d if (k in ("x", "y") or k.startswith("anode_")) and not k.endswith("_rms") and not (k.endswith("_mean") and k[:-5] in d)]
    d = {k: d[f"{k}_mean"] if f"{k}_mean" in d else d[k] for k in keep}
    xy = np.stack([g["X"][..., 0], g["Y"][..., 0]], -1)
    on = lambda a: RegularGridInterpolator((d["x"], d["y"]), a, bounds_error=False, fill_value=0.0)(xy) * g["metal"][..., 0]
    q = sum(d[k] for k in d if k.startswith("anode_q_"))
    dA = np.gradient(d["x"])[:, None] * np.gradient(d["y"])[None, :]
    inside = np.hypot(*np.meshgrid(d["x"], d["y"], indexing="ij")) <= g["R"]
    near = np.argmax(xy @ el["foot"][:, :2].T, -1) if len(el["foot"]) > 1 else np.zeros(xy.shape[:2], int)
    jz = on(d["anode_jz"])
    shear = np.stack([on(d["anode_shear"][i]) for i in (0, 1)]) if "anode_shear" in d else np.zeros((2, *xy.shape[:2]))
    pressure = on(d["anode_pressure"]) if "anode_pressure" in d else np.zeros(xy.shape[:2])
    return dict(q=on(q), spots=[jz * (near == k) for k in range(len(el["foot"]))], near=near, shear=shear, pressure=pressure,
                pressure_force=float((d["anode_pressure"] * dA)[inside].sum()) if "anode_pressure" in d else 0.0,
                current_fraction=float((d["anode_jz"] * dA)[inside].sum() / (d["anode_jz"] * dA).sum()), heat_fraction=float((q * dA)[inside].sum() / (q * dA).sum()),
                current_total=float((d["anode_jz"] * dA).sum()), heat_total=float((q * dA).sum()))


def displaced(w, by):
    """The map w moved by ``by`` cells (two numbers), linear between cells and zero where it comes from outside the grid."""
    at = [jnp.arange(n)[tuple(slice(None) if a == k else None for a in (0, 1))] - by[k] for k, n in enumerate(w.shape)]
    inside = (at[0] >= 0) & (at[0] <= w.shape[0] - 1) & (at[1] >= 0) & (at[1] <= w.shape[1] - 1)
    return jnp.where(inside, map_coordinates(w, jnp.broadcast_arrays(*at), order=1), 0.0)


def em_basis(g, el, sigma_j, sigma_e, ret=0.1, spots=None):
    """Current density and magnetic field in the button per ampere in each electrode.

    Each anode spot is a Gaussian of radius sigma_j on the metal surface carrying one ampere, or the given
    ``spots`` (A/m^2 on the top, one per electrode, then the fields are for those currents); the base is an equipotential
    (copper is 100 times more conducting). The circuit is closed without sources: above the surface the
    spot continues as a column along the rod axis up to the tip and then as the rod; below the base
    the current continues straight down through 2R of copper and then as a line on the axis. Differentiable in ``spots``.
    All layers of ``g`` must have the same height; ``em_on`` carries the result to other layers.
    """
    heights = np.asarray(g["d"][2])
    if np.ptp(heights) > 1e-9 * heights.max():
        raise ValueError(f"em_basis needs layers of one height, not {1e3 * heights.min():.3g} to {1e3 * heights.max():.3g} mm: use em_on with a uniform grid")
    (nx, ny, nz), d, metal = g["n"], (g["d"][0], g["d"][1], float(heights[0])), g["metal"]
    dx, dy, dz = d
    widths = tuple(np.full(k, h) for k, h in zip(g["n"], d))
    cond = np.where(metal, sigma_e, 1e-6 * sigma_e)
    op = flux_form_operator(widths, ("neumann", "neumann", ("dirichlet", "neumann")), jnp.asarray(cond), 0.0, 1.0)
    hm = lambda a, b: 2 * a * b / (a + b)
    P = np.stack([g["X"], g["Y"], g["Z"]], -1)
    nb = round(2 * g["R"] / dz)
    Js, Bs = [], []
    for k, (tip, foot, top) in enumerate(zip(el["tip"], el["foot"], el["top"])):
        w = np.exp(-((g["X"][..., 0] - foot[0]) ** 2 + (g["Y"][..., 0] - foot[1]) ** 2) / (2 * sigma_j**2)) * metal[..., 0]
        w = w / (max(w.sum(), 1e-300) * dx * dy) if spots is None else spots[k]
        phi = op.solve(jnp.zeros(g["n"]).at[..., -1].set(w * dx * dy), rtol=1e-11, max_steps=5000)[0]
        fx = jnp.pad(-hm(cond[1:], cond[:-1]) * (phi[1:] - phi[:-1]) / dx, ((1, 1), (0, 0), (0, 0)))
        fy = jnp.pad(-hm(cond[:, 1:], cond[:, :-1]) * (phi[:, 1:] - phi[:, :-1]) / dy, ((0, 0), (1, 1), (0, 0)))
        fz = -hm(cond[..., 1:], cond[..., :-1]) * (phi[..., 1:] - phi[..., :-1]) / dz
        fz = jnp.concatenate([(-cond[..., 0] * phi[..., 0] / (0.5 * dz))[..., None], fz, -w[..., None]], -1)
        J = jnp.stack([0.5 * (fx[1:] + fx[:-1]), 0.5 * (fy[:, 1:] + fy[:, :-1]), 0.5 * (fz[..., 1:] + fz[..., :-1])])
        nt, slope = round((tip[2] - g["H"]) / dz), (tip - foot) / (tip[2] - foot[2])
        shift = jnp.asarray(slope[:2] * (np.arange(nt)[:, None] + 0.5) * dz / dx)  # the column: the surface spot displaced along the rod axis
        column = jax.vmap(partial(displaced, jnp.asarray(w)))(shift)
        below = jnp.zeros((3, nx, ny, nb)).at[2].set(fz[..., :1])
        Je = jnp.concatenate([below, J, -slope[:, None, None, None] * jnp.moveaxis(column, 0, -1)], -1)
        end = foot + slope * nt * dz
        B = segment_B(P, top, end) + segment_B(P, np.array([0, 0, -nb * dz]), np.array([0, 0, -nb * dz - ret]))
        Js.append(J), Bs.append(jnp.moveaxis(B, -1, 0) + biot_savart(Je, d)[..., nb : nb + nz])
    return jnp.stack(Js), jnp.stack(Bs)


def em_on(g, gu, *args, **kw):
    """``em_basis`` on the uniform grid gu, carried linearly in z to the cells of g."""
    W = interp1d(gu["z"], np.eye(len(gu["z"])), axis=0, fill_value="extrapolate")(g["z"])
    return [a @ W.T for a in em_basis(gu, *args, **kw)]


# ---------------------------------------------------------------- finite-volume kernels
def _take(q, i, ax):
    return jnp.take(q, jnp.array([i]), axis=ax)


def _fgrad(p, ax, d):  # gradient on faces, zero on the two walls
    g = jnp.diff(p, axis=ax) / d
    return jnp.concatenate([0 * _take(g, 0, ax), g, 0 * _take(g, 0, ax)], ax)


def _favg(q, ax):  # cell to face, zero on the two walls
    a = 0.5 * (jnp.take(q, jnp.arange(1, q.shape[ax]), axis=ax) + jnp.take(q, jnp.arange(q.shape[ax] - 1), axis=ax))
    return jnp.concatenate([0 * _take(a, 0, ax), a, 0 * _take(a, 0, ax)], ax)


def _fmin(q, ax):  # smaller neighbour on faces, zero on the two walls
    a = jnp.minimum(jnp.take(q, jnp.arange(1, q.shape[ax]), axis=ax), jnp.take(q, jnp.arange(q.shape[ax] - 1), axis=ax))
    return jnp.concatenate([0 * _take(a, 0, ax), a, 0 * _take(a, 0, ax)], ax)


def _cavg(f, ax):  # face to cell
    n = f.shape[ax]
    return 0.5 * (jnp.take(f, jnp.arange(1, n), axis=ax) + jnp.take(f, jnp.arange(n - 1), axis=ax))


def advect(q, uf, d):
    """Divergence of the Koren-limited flux of the cell field q carried by the face velocities uf."""
    out = 0.0
    for ax in range(3):
        qp = jnp.moveaxis(jnp.pad(q, [(2, 2) if a == ax else (0, 0) for a in range(3)], mode="edge"), ax, 0)
        u = jnp.moveaxis(uf[ax], ax, 0)
        qm2, qm1, q0, q1 = qp[:-3], qp[1:-2], qp[2:-1], qp[3:]

        def face(c, a, b):  # c + phi(r)/2 (c - upwind), r = b/a; where a = 0 the correction vanishes (finite derivatives)
            nz = a != 0
            r = b / jnp.where(nz, a, 1.0)
            return c + 0.5 * jnp.where(nz, jnp.clip(jnp.minimum(2 * r, (1 + 2 * r) / 3), 0.0, 2.0), 0.0) * a

        F = u * jnp.where(u > 0, face(qm1, qm1 - qm2, q0 - qm1), face(q0, q0 - q1, qm1 - q0))
        out = out + jnp.moveaxis(jnp.diff(F, axis=0), 0, ax) / d[ax]
    return out


def _root(q):  # square root with finite derivatives where q = 0 (solid cells at rest, a uniform tracer)
    return jnp.where(q > 0, jnp.sqrt(jnp.where(q > 0, q, 1.0)), 0.0)


def _harm(a, b):  # harmonic mean, zero (with finite derivatives) where both vanish
    s = a + b
    return jnp.where(s > 0, 2 * a * b / jnp.where(s > 0, s, 1.0), 0.0)


def _mark(x):
    """nan where x is not zero, forward and in reverse; linear for JAX."""
    mark = lambda _, x: jnp.where(x == 0, 0.0, jnp.nan)
    return jax.lax.custom_linear_solve(lambda x: x, x, mark, mark)


@jax.custom_jvp
def _times(dr, x):
    """dr x; a change of dr where dr <= 0.5 gives nan if x is not zero, that is, if the entry counts."""
    return dr * x


@_times.defjvp
def _times_jvp(primals, tangents):
    (dr, x), (d_dr, d_x) = primals, tangents
    good = dr > 0.5
    return dr * x, dr * d_x + jnp.where(good, jnp.where(good, x, 0.0) * d_dr, jnp.where(x == 0, 0.0, _mark(d_dr)))


def _divide(b, dr):
    """b/dr for the derivatives of a root x of r(x) = 0 with the slope dr (implicit function theorem).

    The slope limit of 0.5 is an empirical guard on the ten Newton steps of ``Pool.surface``, not an error bound. Observed against
    200 steps: the derivative is off by up to 7e-5 at slopes of 0.52 to 0.65 and by 1.3e-3 in one face just above the limit.
    Where dr <= 0.5 the first and second derivatives are nan if that entry is perturbed (forward) or enters the result (reverse),
    and zero otherwise, so an entry masked by ``jnp.where`` leaves a shared gradient alone. The nan is a sentinel: there ``solve``
    deliberately does not solve the linear system it is given.

    Second derivatives with masked entries: use ``jax.jacrev(jax.jacfwd(f))`` and mask before anything else is done with the
    temperature. Forward over reverse, the order of ``jax.hessian``, multiplies the nan by zero and gives nan if the
    parameter's part of the balance depends on the face temperature, as for the conductivity. So do a square inside the mask, and a
    weight of zero in forward over forward."""
    good = dr > 0.5
    solve = lambda _, b: jnp.where(good, b / jnp.where(good, dr, 1.0), jnp.where(b == 0, 0.0, jnp.nan))
    return jax.lax.custom_linear_solve(lambda x: _times(dr, x), b, solve, symmetric=True)


def diffuse(q, k, d, df, axes=(0, 1, 2), mean=_harm):
    """Divergence of k grad q with face coefficients ``mean`` (harmonic) of the two cells and no flux through the box."""
    out = 0.0
    for ax in axes:
        lo, hi = (lambda a: jnp.take(a, jnp.arange(a.shape[ax] - 1), axis=ax)), (lambda a: jnp.take(a, jnp.arange(1, a.shape[ax]), axis=ax))
        F = mean(lo(k), hi(k)) * (hi(q) - lo(q)) / df[ax]
        z = 0 * _take(F, 0, ax)
        out = out + jnp.diff(jnp.concatenate([z, F, z], ax), axis=ax) / d[ax]
    return out


def laplacian(q, bc, d, df, axes=(0, 1, 2)):
    """Laplacian with ghost = bc*edge value per side: -1 a wall where q vanishes, +1 zero gradient."""
    out = 0.0
    for ax in axes:
        lo, hi = _take(q, 0, ax), _take(q, -1, ax)
        w = (d[ax], d[ax]) if np.ndim(d[ax]) == 0 else (d[ax][:1], d[ax][-1:])
        F = jnp.concatenate([(1 - bc[ax][0]) * lo / w[0], jnp.diff(q, axis=ax) / df[ax], (bc[ax][1] - 1) * hi / w[1]], ax)
        out = out + jnp.diff(F, axis=ax) / d[ax]
    return out


def _up(a):  # value of the cell above (zero above the top)
    return jnp.pad(a[..., 1:], [(0, 0)] * (a.ndim - 1) + [(0, 1)])


def _dn(a):  # value of the cell below (zero below the bottom)
    return jnp.pad(a[..., :-1], [(0, 0)] * (a.ndim - 1) + [(1, 0)])


def zdiffusion(kf, dz):
    """Lower and upper coefficients of d/dz(k d/dz) in flux form: kf the face coefficients (k/distance) between the
    nz cells, no flux through the top and bottom faces. The diagonal is minus their sum."""
    z = jnp.zeros_like(kf[..., :1])
    return jnp.concatenate([z, kf], -1) / dz, jnp.concatenate([kf, z], -1) / dz


# WALE eddy viscosity (Nicoud & Ducros, Flow Turb. Combust. 62, 183 (1999)): C_w^2 = 10.6 C_s^2 (their Eq. 14 calibration)
# with Lilly's C_s = 0.17 gives C_w = 0.55. Turbulent Prandtl number for low-Prandtl fluids, Kays, J. Heat Transfer 116,
# 284 (1994): Pr_t = 0.85 + 0.7/Pe_t with Pe_t = (nu_t/nu) Pr.
WALE_C = 0.55
KAYS = (0.85, 0.7)


def wale(U, d, z):
    """WALE eddy viscosity (C_w Delta)^2 (Sd:Sd)^(3/2) / ((S:S)^(5/2) + (Sd:Sd)^(5/4)), Delta = cell-volume cube root,
    from cell-centred velocities on the graded grid (cell centres ``z`` along the last axis)."""
    G = jnp.stack([jnp.stack([jnp.gradient(U[i], d[0], axis=0), jnp.gradient(U[i], d[1], axis=1), jnp.gradient(U[i], z, axis=2)]) for i in range(3)])
    S = 0.5 * (G + G.transpose(1, 0, 2, 3, 4))
    G2 = jnp.einsum("ik...,kj...->ij...", G, G)
    Sd = 0.5 * (G2 + G2.transpose(1, 0, 2, 3, 4)) - jnp.eye(3)[:, :, None, None, None] * jnp.trace(G2) / 3
    SS, DD = (S**2).sum((0, 1)), (Sd**2).sum((0, 1))
    delta = (d[0] * d[1] * d[2]) ** (1 / 3)
    return (WALE_C * delta) ** 2 * DD**1.5 / (SS**2.5 + DD**1.25 + 1e-30)


def eddy_conductivity(nut, nu, Pr, rho_cp):
    """rho c_p nu_t / Pr_t with Kays' Pr_t = a + b/Pe_t, Pe_t = Pr nu_t/nu, written to stay finite as nu_t -> 0."""
    a, b = KAYS
    return rho_cp * nut**2 * Pr / (a * nut * Pr + b * nu)


def ssprk3(euler, s, dt):
    """Shu-Osher third-order step of a pytree state with the forward-Euler map ``euler``. It loops over the three stages, so
    that the compiled program holds ``euler`` once, which makes a gradient faster and smaller to compile. ``euler``
    must keep the shape and dtype of every entry of the state."""
    def stage(q, w):  # w: weights of the start of the step and of the Euler step from q
        return jax.tree.map(lambda x, y: w[0].astype(x.dtype) * x + w[1].astype(x.dtype) * y, s, euler(q, dt)), None
    s = jax.tree.map(lambda x: x if jnp.issubdtype(x.dtype, jnp.inexact) else 1.0 * x, jax.tree.map(jnp.asarray, s))  # the weights are fractions
    return jax.lax.scan(stage, s, jnp.array([[0.0, 1.0], [0.75, 0.25], [1 / 3, 2 / 3]]))[0]


def rotate_maps(m, k):
    """Anode maps on a square grid symmetric about the axis, turned clockwise (seen from above) by k quarter turns.

    The current density is re-split among the electrodes by the nearest foot; the shear vector turns with the map.
    """
    cw = lambda a: a[::-1, :].T  # value at (x, y) taken from (-y, x)
    q, jz, sh, pr = m["q"], sum(m["spots"]), m["shear"], m["pressure"]
    for _ in range(k % 4):
        q, jz, pr, sh = cw(q), cw(jz), cw(pr), np.stack([cw(sh[1]), -cw(sh[0])])
    return dict(m, q=q, spots=[jz * (m["near"] == j) for j in range(len(m["spots"]))], shear=sh, pressure=pr)


# ---------------------------------------------------------------- the pool
def contact_face(T0, g, hs, hl, R, Tsol, D, Tw):
    """Base face under a contact that rises linearly from hs to hl (W/m2/K) between Tsol and Tsol + D: melted share f and
    temperature of the face, heat flux q into the hearth and dq/dT0. One root of (T - Tw) / (1/h + R) = g (T0 - T), with T0 and g the
    temperature and twice the conductance of the lowest cell and R a resistance in series. Between solidus and liquidus f
    solves a quadratic, linear for D = 0 (a pure metal). nan for hl < hs, which can have several roots."""
    H = hl - hs
    res = lambda T, h: (T - Tw) * h - g * (T0 - T) * (1 + R * h)  # > 0: the face is colder than T
    a, b, c = D * H * (1 + g * R), D * hs + (Tsol - Tw) * H + g * D * (1 + R * hs) - g * (T0 - Tsol) * R * H, res(Tsol, hs)
    frozen, molten = c >= 0, res(Tsol + D, hl) <= 0
    part = ~frozen & ~molten
    root, up = jnp.sqrt(jnp.where(part, b * b - 4 * a * c, 1.0)), part & (b >= 0)  # the form of the root without cancellation
    f = jnp.where(up, -2 * c / jnp.where(up, b + root, 1.0), (root - b) / jnp.where(part & ~up, 2 * a, 1.0))
    f = jnp.where(frozen, 0.0, jnp.where(molten, 1.0, f))
    h = hs + f * H
    u = 1 / (1 / h + R)
    T = jnp.where(part, Tsol + f * D, (g * T0 + u * Tw) / (g + u))
    rise = u * D + (T - Tw) * (u / h) ** 2 * H  # D times the slope of the contact flux in the face temperature
    slope = jnp.where(part, g * rise / jnp.where(part, rise + g * D, 1.0), g * u / (g + u))
    return tuple(jnp.where(H < 0, jnp.nan, x) for x in (f, T, u * (T - Tw), slope))


def solid_layer(T, Tb, dz, df, Tsol, D, v, k_liq):
    """Thickness of solid in columns of cells (last axis of T, heights dz, centres df apart) from the base face at Tb up, m. The heat
    flux is taken as constant between the face and the first centre and between centres, so the solid share of a segment is the mean
    of 1 - f over it, weighted with the molecular conductivity: exact for a column at rest. f rises from Tsol to Tsol + D, with D > 0."""
    Tsol, D = jnp.broadcast_to(Tsol, T.shape), jnp.broadcast_to(D, T.shape)
    a = jnp.concatenate([Tb[..., None], T[..., :-1]], -1)
    lo, wide = (jnp.concatenate([x[..., :1], x[..., :-1]], -1) for x in (Tsol, D))  # of the cell below; first half: of the lowest cell
    rise = T - a
    knots = jnp.stack([(x - a) / jnp.where(rise == 0, 1.0, rise) for x in (300.0 + 0 * lo, v["T_sol"] + 0 * lo, lo, lo + wide)])
    x = jnp.sort(jnp.clip(jnp.concatenate([knots, 0 * a[None], 1 + 0 * a[None]]), 0.0, 1.0), axis=0)  # k and f are linear between these
    mid, w = 0.5 * (x[1:] + x[:-1]), 0.5 * jnp.diff(x, axis=0)
    t = a + jnp.concatenate([mid - w / np.sqrt(3), mid + w / np.sqrt(3)]) * rise  # two Gauss points: exact up to a cubic
    f = jnp.clip((t - lo) / wide, 0.0, 1.0)
    ks = v["k_300"] + (v["k_sol"] - v["k_300"]) * jnp.clip((t - 300) / (v["T_sol"] - 300), 0, 1)
    kw = (ks + f * (k_liq - ks)) * jnp.concatenate([w, w])
    share = jnp.sum((1 - f) * kw, 0) / jnp.sum(kw, 0)
    top = 1 - jnp.clip((T[..., -1] - Tsol[..., -1]) / D[..., -1], 0.0, 1.0)
    return jnp.sum(share * jnp.concatenate([0.5 * dz[:1], df]), -1) + top * 0.5 * dz[-1]


FRONT_WARNING = ("the alloy has a melting or freezing front, and the composition near it is not reliable: diffusion moves the elements "
                 "across the front even where it is at rest. Melting temperature and liquid fraction there follow the composition. "
                 "Runs without `alloy` are not affected.")


class Pool:
    """Button of radius R and height H under ``currents(t)`` amperes in the electrodes ``el``.

    ``tau(t)`` optionally returns the gas shear stress (2, nx, ny) on the surface. ``flow=False``
    solves conduction and melting only; ``frozen=True`` holds the temperature field. ``maps`` is an arc-model
    file of anode maps that replaces the Gaussian spots and supplies the gas shear. The top and the side wall
    radiate; the top also loses heat by evaporation through an argon film ``film`` thick (None: off, 0: vacuum).
    ``maps_period`` turns the maps clockwise by a quarter turn every quarter of that period (stepped stirring).
    ``ny``, ``slip_y`` and ``walls`` set up quasi-two-dimensional side-heated cavities for benchmarks (``slip_y`` True: free-slip
    walls in y; a tuple of axes: free-slip walls normal to each).
    With ``h_liquid`` set, the contact with the hearth rises from ``h_contact`` to ``h_liquid`` with the melted share at the base
    face (``contact_face``), and ``diagnose`` gives the solid layer from the face up as ``skull_face``.
    ``alloy=(A, B)`` makes the scalar c the mass fraction of B (elements of ``metal.ELEMENTS``): solidus and liquidus of
    the ideal-solution lens, latent heat and density mixed by mass and volume, solutal buoyancy, Butler surface tension,
    species evaporation, and diffusion of the liquid composition. Without it c is a passive tracer.
    ``free_surface`` (None: rigid flat lid) is True, a peak arc pressure (Pa, Gaussian of radius sigma_j on each
    foot) or a function t -> load (Pa, (nx, ny)) for a deformable top
    in the small-amplitude limit: the state gains the height ``eta`` and the top pressure ``ps``, d eta/dt = w_top on the
    fixed plane, ps = rho g eta - gamma lap(eta) + load (``surface.free_top_projector``, implicit in eta). Solid columns
    keep their eta. With evaporation on, the vapour recoil ``metal.recoil`` adds to the load. Valid while eta/H and the slope stay small; heat and current maps do not see eta.
    Properties default to :mod:`meltax.metal`.
    """

    def __init__(self, R, H, el, currents, n=40, tau=None, flow=True, D=5e-9, margin=1.1, frozen=False, sweeps=2, top=1.0,
                 forces=("lorentz", "marangoni", "buoyancy", "shear"), maps=None, film=1e-3, ny=None, slip_y=False, walls=None, maps_period=None, alloy=None, les=None, free_surface=None, **over):
        v = self.v = _props(over)
        if v.get("h_liquid") is not None and not isinstance(v["h_liquid"] - v["h_contact"], jax.core.Tracer) and v["h_liquid"] < v["h_contact"]:
            raise ValueError(f"h_liquid = {v['h_liquid']:g} is below h_contact = {v['h_contact']:g} W/m2/K: the base face can have several temperatures")
        if "emissivity" in over and "emissivity_liquid" not in over:  # one value given: use it for both phases
            v["emissivity_liquid"] = over["emissivity"]
        g, gu = grid(R, H, n, margin, top, ny=ny), grid(R, H, n, margin, ny=ny)
        self.walls, self.slip = walls, ((1,) if slip_y is True else tuple(slip_y or ()))
        self.g, self.gu, self.el = g, gu, el
        self.d, self.df = (g["d"][0], g["d"][1], jnp.asarray(g["d"][2])), (g["df"][0], g["df"][1], jnp.asarray(g["df"][2]))
        self.metal, self.flow, self.frozen, self.on = jnp.asarray(g["metal"], float), flow, frozen, {k: float(k in forces) for k in ("lorentz", "marangoni", "buoyancy", "shear")}
        self.currents, self.tau, self.D, self.sweeps = currents, tau, D, sweeps
        if free_surface is None or callable(free_surface):
            self.load = free_surface
        else:  # True: no load; a number: that peak arc pressure (Pa) on each foot, Gaussian of radius sigma_j
            pa = 0.0 if free_surface is True else float(free_surface)
            pa = pa * sum(np.exp(-((g["X"][..., 0] - f[0]) ** 2 + (g["Y"][..., 0] - f[1]) ** 2) / (2 * v["sigma_j"] ** 2)) for f in el["foot"])
            self.load = lambda t: jnp.asarray(pa)
        if free_surface is not None:
            self.top_solve = FS.free_top_projector(g["n"], g["d"][0], g["d"][2], g["df"][2], v["rho"], v["gamma"], v.get("gravity", M.G))
        self.pois = fast_diagonal((np.full(g["n"][0], g["d"][0]), np.full(g["n"][1], g["d"][1]), g["d"][2]), ("neumann",) * 3)
        self.maps = anode_maps(maps, gu, el) if maps else None
        self.period = maps_period if maps else None
        phases = [rotate_maps(self.maps, k) for k in range(4 if maps_period else 1)] if maps else [None]
        if maps:  # the arc model's maps carry the amperes and watts: unit "currents"
            tau_all = jnp.asarray(np.stack([m["shear"] for m in phases]))
            self.currents, self.tau = (lambda t: jnp.ones(len(el["foot"]))), (lambda t: tau_all[self.phase(t)])
        Jb, Bb = [], []
        for m in phases:
            if "lorentz" in forces or maps:
                J, B = em_on(g, gu, el, v["sigma_j"], v["sigma_e"], spots=m and m["spots"])
            else:  # no Lorentz force: skip the field solve
                J = B = np.zeros((len(el["foot"]), 3, *g["n"]))
            Jb.append(J), Bb.append(B)
        self.Jb, self.Bb = jnp.asarray(np.stack(Jb)), jnp.asarray(np.stack(Bb))
        X2, Y2 = g["X"][..., 0], g["Y"][..., 0]
        self.qb = jnp.asarray(np.stack([
            v["arc_efficiency"] * v["arc_voltage"] / (2 * np.pi * v["sigma_q"] ** 2)
            * np.exp(-((X2 - f[0]) ** 2 + (Y2 - f[1]) ** 2) / (2 * v["sigma_q"] ** 2)) * g["metal"][..., 0] for f in el["foot"]]))
        self.qb = self.qb[None]
        if maps:
            self.qb = jnp.asarray(np.stack([np.stack([m["q"]] + [0 * m["q"]] * (len(el["foot"]) - 1)) for m in phases]))
        m, self.film = g["metal"], film
        edge = sum(m & ~np.roll(m, sh, ax) for ax in (0, 1) for sh in (1, -1))  # exposed side faces per cell
        self.side = jnp.asarray(edge * (np.pi / 4) / g["d"][0])  # area per volume; pi/4 undoes the staircase
        self.hs = v["cp_sol"] * v["T_sol"]
        self.hl = self.hs + v["latent"] + 0.5 * (v["cp_sol"] + v["cp_liq"]) * (v["T_liq"] - v["T_sol"])
        self.alloy, self.les, self.front_said, self.limit_said = alloy, bool(les), False, False
        if alloy:  # lens tabulated in temperature between the two melting points, as mass fractions of B
            Tt = np.linspace(*sorted(M.ELEMENTS[e][0] for e in alloy), 801)[1:-1]
            mass = lambda x: x * M.ELEMENTS[alloy[1]][2] / (x * M.ELEMENTS[alloy[1]][2] + (1 - x) * M.ELEMENTS[alloy[0]][2])
            cl, cs = (np.clip(mass(np.asarray(a, float)), 0, 1) for a in M.lens(Tt, *alloy))
            o = slice(None, None, 1 if cl[-1] > cl[0] else -1)  # increasing composition, for the inverse tables
            self.lens = tuple(jnp.asarray(a) for a in (Tt, cl, cs[o], Tt[o], cl[o], Tt[o]))

    def _phase(self, c):
        """Specific enthalpies at the solidus and liquidus, and the solidus and liquidus temperatures, of composition c."""
        v = self.v
        if not self.alloy or c is None:
            return self.hs, self.hl, v["T_sol"], v["T_liq"]
        Tsol, Tliq = jnp.interp(c, *self.lens[2:4]), jnp.interp(c, *self.lens[4:6])
        hs = v["cp_sol"] * Tsol
        L = sum(w * M.ELEMENTS[e][1] / M.ELEMENTS[e][2] for w, e in ((1 - c, self.alloy[0]), (c, self.alloy[1])))
        return hs, hs + L + 0.5 * (v["cp_sol"] + v["cp_liq"]) * (Tliq - Tsol), Tsol, Tliq

    def melting(self, c, width=50.0):
        """Constants ``v`` with the solidus and liquidus of composition c, for the emissivity and the hearth contact; ``v``
        itself without ``alloy``. The range is at least ``width`` (K) wide, because a pure metal has none: 50 K for the emissivity
        and 10 K for the contact. Both are choices of the model, not properties: Ti (0 K) and Ti-10Nb (30 K) get the 50 K. A
        narrow range makes the emissivity, and with it the loss of the face, fall steeply. With k = 25 W/mK, emissivities 0.39 and
        0.32 and no lid, the face balance of pure Nb has one root for top cells up to 15 mm at 50 K and up to 2.3 mm at 10 K.
        The heat content (``_phase``) has no least width: a pure metal takes up its latent heat at one temperature."""
        if not self.alloy or c is None:
            return self.v
        _, _, Tsol, Tliq = self._phase(c)
        return dict(self.v, T_sol=Tsol, T_liq=jnp.maximum(Tliq, Tsol + width))

    def phase(self, t):
        """Index of the quarter turn of the anode maps at time t (0 when they do not turn)."""
        return 0 if not self.period else (jnp.floor(4 * t / self.period).astype(int) % 4)

    def thermo(self, h, c=None):
        """Temperature and liquid fraction from the specific enthalpy (and the composition, with ``alloy``)."""
        v, (hs, hl, Tsol, Tliq) = self.v, self._phase(c)
        f = jnp.clip((h - hs) / (hl - hs), 0.0, 1.0)
        T = jnp.where(h < hs, h / v["cp_sol"], jnp.where(h < hl, Tsol + f * (Tliq - Tsol), Tliq + (h - hl) / v["cp_liq"]))
        return T, f * self.metal

    def enthalpy(self, T, c=None):
        v, (hs, hl, Tsol, Tliq) = self.v, self._phase(c)
        width = jnp.where(Tliq > Tsol, Tliq - Tsol, 1.0)  # a pure metal has no mush; keeps the gradient finite
        return jnp.where(T < Tsol, v["cp_sol"] * T, jnp.where(T < Tliq, hs + (hl - hs) * (T - Tsol) / width, hl + v["cp_liq"] * (T - Tliq)))

    def x_top(self, c):
        """Mole fraction of B in the top cells (alloy runs)."""
        return M.mole_fraction(c[..., -1], *self.alloy)

    def init(self, T0=300.0):
        n = self.g["n"]
        z = jnp.zeros(n)
        uf = (jnp.zeros((n[0] + 1, n[1], n[2])), jnp.zeros((n[0], n[1] + 1, n[2])), jnp.zeros((n[0], n[1], n[2] + 1)))
        s = dict(U=jnp.zeros((3, *n)), uf=uf, p=z, h=self.enthalpy(T0 + z), c=z, t=jnp.zeros(()))
        return s if self.load is None else dict(s, eta=z[..., 0], ps=z[..., 0])

    def eddy(self, U, f):
        """Eddy viscosity (WALE) in the liquid, m^2/s; zero without ``les``."""
        return wale(U, self.d, jnp.asarray(self.g["z"])) * (f > 0.99) if self.les else 0.0 * f

    def force(self, T, f, t, par=None, c=None, U=None):
        """Lorentz, buoyancy and surface-stress force density, N/m^3, and its parts: Lorentz, buoyancy, Marangoni and gas
        shear (the last two as force densities on the top cells)."""
        v, (dx, dy, dz), on = self.v, (self.d[0], self.d[1], self.d[2][-1]), self.on
        I = self.currents(t) * (1.0 if par is None else par["current"])
        ph = self.phase(t)
        lor = on["lorentz"] * jnp.cross(jnp.tensordot(I, self.Jb[ph], 1), jnp.tensordot(I, self.Bb[ph], 1), axis=0)
        buo = on["buoyancy"] * v["rho"] * v.get("gravity", M.G) * v["beta"] * (T - v["T_liq"]) * f
        Ts, gT = self.surface(T, self.conductivity(T, f, U), t, par=par, c=c)[0], on["marangoni"] * v["dgamma_dT"] * (1.0 if par is None else par["dgamma_dT"])
        if v.get("sulphur") is not None:  # temperature-dependent d gamma/dT of a sulphur-bearing steel (Sahoo et al. 1988)
            gT = gT / v["dgamma_dT"] * M.dgamma_dT_sahoo(Ts, v["sulphur"])
        mar = jnp.stack([gT * jnp.gradient(Ts, dx, axis=0), gT * jnp.gradient(Ts, dy, axis=1)])
        if self.alloy:  # solutal and thermal: the gradient of the Butler surface tension; solutal buoyancy by volume mixing
            gam = M.butler(Ts, self.x_top(c), *self.alloy)
            mar = on["marangoni"] * jnp.stack([jnp.gradient(gam, dx, axis=0), jnp.gradient(gam, dy, axis=1)])
            rho_c = 1 / ((1 - c) / M.ELEMENTS[self.alloy[0]][3] + c / M.ELEMENTS[self.alloy[1]][3])
            buo = buo - on["buoyancy"] * v.get("gravity", M.G) * (rho_c - v["rho"]) * f
        gas = self.tau(t) * on.get("shear", 1.0) if self.tau is not None else 0 * mar
        fl = f[..., -1] * jnp.roll(f[..., -1], 1, 0) * jnp.roll(f[..., -1], -1, 0) * jnp.roll(f[..., -1], 1, 1) * jnp.roll(f[..., -1], -1, 1)
        sx, sy = (mar + gas) * fl / dz
        F = lor.at[2].add(buo).at[0, :, :, -1].add(sx).at[1, :, :, -1].add(sy)
        return F, (lor * f, buo, mar * fl / dz, gas * fl / dz)

    def damping(self, f, dt):
        """Implicit Darcy factor: 1 in the liquid, 0 in the solid and outside the button."""
        return 1 / (1 + dt * self.v["darcy"] * (1 - f) ** 2 / (f**3 + 1e-3) / self.v["rho"])

    def conductivity(self, T, f, U=None):
        """Molecular conductivity; with ``les`` and a velocity, plus the eddy conductivity of the WALE viscosity."""
        v = self.v
        ks = v["k_300"] + (v["k_sol"] - v["k_300"]) * jnp.clip((T - 300) / (v["T_sol"] - 300), 0, 1)
        k = jnp.where(self.metal > 0, ks + f * (v["k_liq"] - ks), 0.0)
        if self.les and U is not None:
            k = k + eddy_conductivity(self.eddy(U, f), v["mu"] / v["rho"], v["mu"] * v["cp_liq"] / v["k_liq"], v["rho"] * v["cp_liq"])
        return k

    def vapour(self, c):
        """Vapour table (metal.VAPOUR layout) of the top cells: the alloy's own species with the local activities (Raoult,
        times metal.V['gamma_Al'] for Al in Ti; elements without a vapour fit are left out), or v['vapour']."""
        if not self.alloy or c is None:
            return self.v.get("vapour")
        x = self.x_top(c)
        act = {self.alloy[0]: 1 - x, self.alloy[1]: x * (self.v["gamma_Al"] if self.alloy == ("Ti", "Al") else 1.0)}
        return {e: (*M.VAPOUR[e][:3], act[e]) for e in self.alloy if e in M.VAPOUR}

    def loss(self, Ts, c=None):
        """Radiation plus evaporation from a surface at Ts, W/m^2."""
        out = M.radiation(Ts, self.melting(None if c is None else c[..., -1]))
        return out if self.film is None else out + M.evaporation(Ts, self.film or None, species=self.vapour(c))[1]

    def evaporated(self, T, k, t, par=None, c=None):
        """Face temperature and the evaporated mass flux per species, kg/(m^2 s), consistent with the face energy balance.

        The flux law of ``metal.evaporation`` is smooth and increasing in Ts through the boiling point, so the face balance
        has one root there too and the flux read at Ts is the one the balance removes. ``euler`` (composition sink) and
        ``diagnose`` use this flux."""
        Ts = self.surface(T, k, t, par=par, c=c)[0]
        return Ts, M.evaporation(Ts, self.film or None, species=self.vapour(c))[0]

    def surface(self, T, k, t, iterations=10, par=None, c=None):
        """Temperature on the top face, the arc flux and the loss there.

        The face lies half a cell above the top cell centre: Ts = T_top + (q_arc - loss(Ts)) dz/(2 k). The residual is
        increasing and convex in Ts (``metal.evaporation``) except between T_sol and T_liq, where a lower emissivity of the
        liquid makes the loss fall with Ts. Safeguarded Newton starts at the upper end of a bracket and stays inside it. The
        bracket takes the radiation at T_top with the larger of the two emissivities. A face colder than T_top loses at most
        the evaporation at T_top plus this radiation, or plus 0 where a hotter lid makes it negative. A face hotter than T_top
        gains at most this radiation from the lid. Both need an arc flux of at least 0 and evaporation that rises with Ts. The
        upper end is capped at T_boil + 500 K. The derivative is that of the implicit function theorem with the true slope dr
        of the residual, about 0.98 in the melting range of a 12-cell furnace button and at least 1 elsewhere. A thicker or
        less conducting top cell lowers dr there; Newton then converges slowly, and the derivative is nan for dr <= 0.5
        (``_divide``). A face at the upper limit does not meet the balance: its temperature is that constant and its derivative
        is zero. Where a face reaches or leaves the limit only one-sided derivatives exist. ``diagnose`` reports the relative
        residual, ``at_limit`` the faces and the heat concerned.
        """
        arc = jnp.tensordot(self.currents(t), self.qb[self.phase(t)], 1) * (1.0 if par is None else par["current"] * par["arc_efficiency"])
        # outside the metal k = 0 and Ts = T_top: evaluate there at k = 1 so the discarded branch has a finite gradient
        c, comp = 0.5 * self.d[2][-1] / jnp.maximum(jnp.where(self.metal[..., -1] > 0, k[..., -1], 1.0), 1e-9), c
        res = lambda x: x - T[..., -1] - (arc - self.loss(x, comp)) * c
        v, top = self.melting(None if comp is None else comp[..., -1]), T[..., -1]
        e = jnp.maximum(v["emissivity"], v.get("emissivity_liquid", v["emissivity"]))
        grey = M.radiation(top, dict(v, emissivity=e, emissivity_liquid=e))  # negative below a hot lid
        lo = top - (self.loss(top, comp) - M.radiation(top, v) + jnp.maximum(grey, 0.0)) * c  # residual <= 0
        lo = jnp.maximum(lo, jnp.minimum(top, 100.0))  # a physical temperature: at 100 K the walls are warmer and nothing evaporates
        hi = jnp.maximum(jnp.minimum(top + (arc - jnp.minimum(grey, 0.0)) * c, M.T_BOIL + 500.0), top)  # residual >= 0 before the cap

        def newton(b):  # kept inside the bracket
            i, x, lo, hi, _ = b
            r, dr = jax.jvp(res, (x,), (jnp.ones_like(x),))
            lo, hi = jnp.where(r < 0, x, lo), jnp.where(r < 0, hi, x)
            n = x - r / jnp.maximum(dr, 1.0)
            n = jnp.clip(n, lo, hi)
            return i + 1, n, lo, hi, jnp.any((self.metal[..., -1] > 0) & (jnp.abs(n - x) > 1e-9 * x))

        # after a step below 1e-9 of the temperature the next one is below rounding; where dr < 1 (the slope is held at 1) convergence
        # is linear and for dr above 0.5 the root is good to about 1e-9 of the temperature
        root = lambda x: jax.lax.while_loop(lambda b: b[4] & (b[0] < iterations), newton, (0, x, lo, hi, jnp.asarray(True)))[1:3]
        # value: the Newton root; derivatives: implicit function theorem. The face outside the metal is discarded below
        slope = lambda dr: jnp.where(self.metal[..., -1] > 0, dr, jnp.maximum(dr, 1.0))
        lo, hi = jax.lax.stop_gradient((lo, hi))
        Ts, below = jax.lax.custom_root(res, hi, lambda _, x: root(x),
                                        lambda g, b: _divide(b, slope(g(jnp.ones_like(b)))), has_aux=True)
        # Newton starts at ``hi`` and raises its lower end to it if the residual is negative there. At the limit this means that
        # the balance has no root below: the face is at the limit, a constant and not a root (or at T_top, if hotter)
        limit = jnp.maximum(M.T_BOIL + 500.0, top)
        Ts = jnp.where((hi >= limit) & (below >= hi), limit, Ts)
        Tb = jax.lax.stop_gradient(Ts)
        self._newton_residual = jnp.max(jnp.where(self.metal[..., -1] > 0, jnp.abs(jax.lax.stop_gradient(res(Tb))) / jnp.maximum(jnp.abs(Tb), 1.0), 0.0))
        Ts = jnp.where(self.metal[..., -1] > 0, Ts, T[..., -1])
        # the cell receives what half a cell of conduction carries from the face, (Ts - T_top)/c; the face loses the rest.
        # This equals loss(Ts) where the balance holds. While the face cools without an arc, the cell loses at most the
        # evaporation at T_top plus the radiation there with the larger emissivity, or plus 0 where that is negative. This keeps
        # coarse top cells positive.
        out = (arc - (Ts - T[..., -1]) / c) * self.metal[..., -1]
        return Ts, arc, out

    @partial(jax.jit, static_argnums=(0,))
    def at_limit(self, s):
        """Top faces at the temperature limit whose heat balance is not met, all top faces, and the share of the arc heat that
        these faces take as a loss without a loss law for it."""
        T, f = self.thermo(s["h"], s["c"])
        Ts, arc, lost = self.surface(T, self.conductivity(T, f, s["U"]), s["t"], par=s.get("par"), c=s["c"])
        top, gap = self.metal[..., -1] > 0, lost - self.loss(Ts, s["c"])
        bad = top & (Ts >= M.T_BOIL + 500.0) & (gap > 1e-3 * jnp.max(jnp.abs(arc) * top))
        return bad.sum(), top.sum(), jnp.sum(bad * gap) / jnp.maximum(jnp.sum(jnp.abs(arc) * top), 1e-30)

    def limit_text(self, n, m, share):
        return (f"{int(n)} of {int(m)} surface faces are at the temperature limit of {M.T_BOIL + 500.0:.0f} K and do not balance their heat; "
                f"{100 * float(share):.2g} % of the arc heat is lost there without a loss law for it, and the results are not reliable")

    def hearth(self, T, k, par=None, c=None):
        """Melted share and temperature of the base face, heat flux into the hearth and its derivative in the temperature of the lowest cell.
        The contact conductance ``h_contact`` is in series with the crucible seat (``R_seat`` m2K/W) and half the lowest cell. With
        ``h_liquid`` it rises with the melted share of the face (``contact_face``), in the melting range of the lowest cell."""
        v = self.melting(None if c is None else c[..., 0], 10.0)
        T0, s_h, R, half = T[..., 0], 1.0 if par is None else par["h_contact"], v.get("R_seat", 0.0), 0.5 * self.d[2][0] / jnp.maximum(k[..., 0], 1e-9)
        if v.get("h_liquid") is not None:
            return contact_face(T0, 1 / half, v["h_contact"] * s_h, v["h_liquid"] * s_h, R, v["T_sol"], v["T_liq"] - v["T_sol"], v["T_water"])
        Rb = 1 / (v["h_contact"] * s_h) + R + half
        base = (T0 - v["T_water"]) / Rb
        Tb = T0 - base * half
        return jnp.clip((Tb - v["T_sol"]) / (v["T_liq"] - v["T_sol"]), 0.0, 1.0), Tb, base, 1 / Rb

    def solid_layer(self, T, Tb, c=None):
        """``solid_layer`` of each column for the base face at Tb, m. Melting ranges below 10 K count as 10 K (``melting``)."""
        m = self.melting(c, 10.0)
        return solid_layer(T, Tb, self.d[2], self.df[2], m["T_sol"], m["T_liq"] - m["T_sol"], self.v, self.v["k_liq"])

    def fluxes(self, T, k, t, par=None, slopes=False, c=None):
        """Arc heating, radiation plus evaporation, and hearth loss, W/m^2, on the top and base faces. With ``slopes``
        also the derivatives of the top-cell gain arc - rad and of the base loss with respect to the end-cell temperatures."""
        Ts, arc, rad = self.surface(T, k, t, par=par, c=c)
        base, dB = (x * self.metal[..., 0] for x in self.hearth(T, k, par, c)[2:])
        if not slopes:
            return arc, rad, base
        # the face balance Ts = T_top + (arc - loss(Ts)) c gives d(gain)/d T_top = -L'/(1 + L' c), L' = d loss/d Ts
        c_top, Lp = 0.5 * self.d[2][-1] / jnp.maximum(k[..., -1], 1e-9), jax.jvp(lambda x: self.loss(x, c), (Ts,), (jnp.ones_like(Ts),))[1]
        return arc, rad, base, -Lp / (1 + Lp * c_top) * self.metal[..., -1], dB

    newton = 2  # Newton iterations of the implicit vertical conduction (tridiagonal Jacobian in each column)

    def conduct_z(self, h, k, t, par, dt, c=None):
        """Backward-Euler step of vertical conduction with the arc, radiation, evaporation and hearth fluxes on the end
        cells: rho (h' - h) = dt [d/dz(k dT'/dz) + top gain(T'_top)/dz_top - base loss(T'_0)/dz_0], T' = T(h'). Newton on
        h' with the piecewise-linear T(h); k is taken at the start of the stage. Conservative: the column energy changes by
        dt times the end fluxes of the last linearisation."""
        v, dz, rho = self.v, self.d[2], self.v["rho"]
        lo, hi = zdiffusion(_harm(k[..., :-1], k[..., 1:]) / self.df[2], dz)
        top, bot = (jnp.arange(len(dz)) == len(dz) - 1) / dz, (jnp.arange(len(dz)) == 0) / dz
        h1, (hs, hl, Tsol, Tliq) = h, self._phase(c)
        for _ in range(self.newton):
            T = self.thermo(h1, c)[0]
            sl = jnp.where(h1 < hs, 1 / v["cp_sol"], jnp.where(h1 < hl, (Tliq - Tsol) / (hl - hs), 1 / v["cp_liq"]))
            arc, rad, base, dG, dB = self.fluxes(T, k, t, par, slopes=True, c=c)
            div = hi * (_up(T) - T) - lo * (T - _dn(T)) + (arc - rad)[..., None] * top - base[..., None] * bot
            res = rho * (h1 - h) - dt * div
            dg = rho + dt * sl * (lo + hi - dG[..., None] * top + dB[..., None] * bot)
            h1 = h1 - zsolve(res, -dt * lo * _dn(sl), dg, -dt * hi * _up(sl))
        return h1

    def euler(self, s, dt):
        v, d, df = self.v, self.d, self.df
        rho, nu = v["rho"], v["mu"] / v["rho"]
        T, f = self.thermo(s["h"], s["c"])
        k = self.conductivity(T, f, s["U"])
        par = s.get("par")
        q = diffuse(T, k, d, df, (0, 1))  # vertical conduction and the top and base fluxes: implicit, conduct_z
        if self.walls is not None:  # walls x = -L, +L held at the given temperatures (side-heated cavity)
            q = q.at[0].add(k[0] * (self.walls[0] - T[0]) / (0.5 * d[0] ** 2)).at[-1].add(k[-1] * (self.walls[1] - T[-1]) / (0.5 * d[0] ** 2))
        q = q - self.side * M.radiation(T, self.melting(s["c"]))
        U, uf, p = s["U"], s["uf"], s["p"]
        if self.flow:
            F, _ = self.force(T, f, s["t"], par, s["c"], U)
            nut = self.eddy(U, f)
            bcs = [((-1.0, -1.0),) * 2 + ((-1.0, 1.0),)] * 2 + [((-1.0, -1.0),) * 3]
            # free-slip, impermeable walls normal to the axes in ``slip``
            bcs = [tuple((1.0, 1.0) if (ax in self.slip and i != ax) else b for ax, b in enumerate(bcs[i])) for i in range(3)]
            fs = self.load is not None
            if fs:  # free top: w has zero gradient there and the top face carries the pressure ps
                load = self.load(s["t"])
                if self.film is not None:  # plus the vapour recoil (metal.recoil) at the face temperature
                    Ts = self.surface(T, k, s["t"], par=par, c=s["c"])[0]
                    load = load + M.recoil(Ts, self.film or None, species=self.vapour(s["c"])) * self.metal[..., -1]
                bcs[2] = bcs[2][:2] + ((-1.0, 1.0),)
            grad = lambda q, i: _fgrad(q, i, df[i]).at[..., -1].set((s["ps"] - q[..., -1]) * 2 / d[2][-1]) if fs and i == 2 else _fgrad(q, i, df[i])
            # eddy part of the viscous term in the simple form div(nu_t grad U) (no-flux faces; the molecular part keeps the wall ghosts)
            Us = [U[i] + dt * (-advect(U[i], uf, d) + nu * laplacian(U[i], bcs[i], d, df, (0, 1)) + (diffuse(U[i], nut, d, df, (0, 1)) if self.les else 0.0)
                               + (F[i] - _cavg(grad(p, i), i)) / rho) for i in range(3)]
            nuf = nu + (0.5 * (nut[..., :-1] + nut[..., 1:]) if self.les else 0.0)
            lo, hi = zdiffusion(nuf / df[2], d[2])  # vertical viscous term implicit; ghost = bc * edge value on the two faces
            ends = lambda b: (1 - b[0]) * (jnp.arange(len(d[2])) == 0) / d[2][0] ** 2 + (1 - b[1]) * (jnp.arange(len(d[2])) == len(d[2]) - 1) / d[2][-1] ** 2
            Us = zsolve(jnp.stack(Us), -dt * lo, 1 + dt * (lo + hi + (nu + nut) * jnp.stack([ends(bcs[i][2]) for i in range(3)])[:, None, None]), -dt * hi)  # one batched solve
            damp = self.damping(f, dt)
            gate = [_fmin(damp, i) for i in range(3)]
            Us = Us * damp
            uf2 = [_favg(Us[i], i) for i in range(3)]
            if fs:
                uf2[2], gate[2], ps = uf2[2].at[..., -1].set(Us[2][..., -1]), gate[2].at[..., -1].set(damp[..., -1]), s["ps"]
            for _ in range(self.sweeps):  # alternate: close the faces of the solid, then remove the divergence
                uf2 = [uf2[i] * gate[i] for i in range(3)]
                b = -(rho / dt) * sum(jnp.diff(uf2[i], axis=i) / d[i] for i in range(3))
                if fs:
                    B = FS.plane_pressure(s["eta"] + dt * uf2[2][..., -1], load, jnp.ones_like(ps), d[0], rho, v["gamma"], v.get("gravity", M.G), "free") - ps
                    dp, gtop = self.top_solve(b, B, dt)
                    ps = ps + dp[..., -1] + 0.5 * d[2][-1] * gtop
                else:
                    dp = self.pois.solve(b)
                gp = [_fgrad(dp, i, df[i]) for i in range(3)]
                if fs:
                    gp[2] = gp[2].at[..., -1].set(gtop)
                Us, p = (Us - dt / rho * jnp.stack([_cavg(gp[i], i) for i in range(3)])) * damp, p + dp
                uf2 = [uf2[i] - dt / rho * gp[i] for i in range(3)]
            U, uf2 = Us, tuple(uf2)
        else:
            uf2 = uf
        h = s["h"] if self.frozen else self.conduct_z(s["h"] + dt * (-advect(s["h"], uf, d) + q / rho), k, s["t"], par, dt, s["c"])
        c = s["c"] + dt * -advect(s["c"], uf, d)
        if not self.alloy:  # passive tracer diffusing in the liquid; vertical part implicit
            lo, hi = zdiffusion(_harm(self.D * f[..., :-1], self.D * f[..., 1:]) / df[2], d[2])
            c = zsolve(c + dt * diffuse(s["c"], self.D * f, d, df, (0, 1)), -dt * lo, 1 + dt * (lo + hi), -dt * hi)
        else:  # mixture composition; the flux follows the liquid composition: c where molten, the liquidus value at T elsewhere
            lam = (f >= 1.0) * 1.0
            mu_ = (1 - lam) * jnp.clip(jnp.interp(T, self.lens[0], self.lens[1]), 0.0, 1.0)
            kc = self.D * (f + 1e-12) * self.metal  # face coefficient: arithmetic mean of D f between metal cells, so a
            mean = lambda a, b: jnp.where((a > 0) & (b > 0), 0.5 * (a + b), 0.0)  # liquid-solid face carries D/2
            lo, hi = zdiffusion(mean(kc[..., :-1], kc[..., 1:]) / df[2], d[2])
            c = c + dt * (diffuse(lam * s["c"] + mu_, kc, d, df, (0, 1), mean) + hi * (_up(mu_) - mu_) - lo * (mu_ - _dn(mu_)))
            if self.film is not None:  # evaporation removes each species from the top cells
                J = self.evaporated(T, k, s["t"], par=par, c=s["c"])[1]
                JA, JB = (J.get(e, 0.0) for e in self.alloy)
                c = c.at[..., -1].add(-dt * (JB - s["c"][..., -1] * (JA + JB)) / (rho * d[2][-1]) * self.metal[..., -1])
            c = zsolve(c, -dt * lo * _dn(lam), 1 + dt * (lo + hi) * lam, -dt * hi * _up(lam))
        out = dict(U=U, uf=uf2, p=p, h=h, c=c, t=s["t"] + dt)
        if self.load is not None:  # solid columns keep their height
            out.update(eta=s["eta"] + dt * uf2[2][..., -1] * self.damping(f, dt)[..., -1], ps=ps if self.flow else s["ps"])
        return out if par is None else dict(out, par=par)

    def advance(self, s, dt, steps, checkpoint=True, ratio=False):
        """``steps`` SSP-RK3 steps of size ``dt``. Reverse mode keeps the state of every step and recomputes its internals; with
        ``checkpoint=False`` it keeps the internals too, which takes far more memory and saves the recomputation.

        The step ``timestep`` recommends falls as the metal melts and flows. With ``ratio=True`` the result is the state and the
        sampled maximum of ``dt`` over that step, taken before steps 1, 11, 21, ... and before the last one: above 1, ``dt``
        exceeds the recommended step; nan means that at least one sampled limit was invalid; it has no derivative. A plain
        call and a plain ``jax.grad`` warn in both cases. Inside ``jax.jit`` and ``jax.vmap`` nothing can warn: return the ratio and
        check it.

        For ``alloy`` runs with a melting front, and once per pool for faces at the surface temperature limit (``at_limit``), it
        warns too. Both look only at the state at the end of the call. No warning is given inside ``jax.jit`` or ``jax.grad``."""
        s, worst = self._advance(s, dt, steps, checkpoint)
        if not isinstance(worst, jax.core.Tracer) and not worst <= 1.0:
            warnings.warn(f"advance: at least one sampled limit of the step was invalid (dt = {float(dt):.3g} s)" if jnp.isnan(worst) else
                          f"advance: dt = {float(dt):.3g} s exceeds the solver's recommended step, by up to {float(worst):.3g} times (sampled maximum); "
                          f"the smallest recommended step seen was {float(dt / worst):.3g} s", stacklevel=2)
        if not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(s)):
            if self.alloy and self.front(s):
                warnings.warn("advance: " + FRONT_WARNING, stacklevel=2)
            if not self.limit_said and (hot := self.at_limit(s))[0] > 0:
                self.limit_said = True  # once per pool
                warnings.warn("advance: " + self.limit_text(*hot), stacklevel=2)
        return (s, worst) if ratio else s

    def front(self, s):
        """True where an ``alloy`` run holds both wholly solid metal and melt, with diffusion of composition switched on."""
        f, m = self.thermo(s["h"], s["c"])[1], self.metal > 0
        return bool(self.alloy) and bool(jnp.any(jnp.asarray(self.D) > 0) & jnp.any(m & (f <= 0)) & jnp.any(m & (f > 0)))

    @partial(jax.jit, static_argnums=(0, 3, 4))
    def _advance(self, s, dt, steps, checkpoint):
        step = lambda x: ssprk3(self.euler, x, dt)
        step = jax.checkpoint(step) if checkpoint else step

        def sample(x, worst):
            limit = self._dt(jax.lax.stop_gradient(x))
            return jnp.maximum(worst, jnp.where(jnp.isfinite(limit) & (limit > 0), jax.lax.stop_gradient(dt) / limit, jnp.nan))  # keeps a nan

        def body(i, c):
            x, worst = c
            return step(x), jax.lax.cond((i % 10 == 0) | (i == steps - 1), sample, lambda x, worst: worst, x, worst)
        return jax.lax.fori_loop(0, steps, body, (s, jnp.asarray(0.0)))

    @partial(jax.jit, static_argnums=(0, 2))
    def march(self, s, steps, end, scale=1.0):
        """``steps`` SSP-RK3 steps, each with the step ``timestep`` allows for the current state, stopping at ``end``."""
        def step(i, x):
            dn, rem = scale * self._dt(x), end - x["t"]  # ``scale`` is traced: halving it on a retry really halves the step
            # land on ``end`` without a sliver step: the incremental pressure scales as 1/dt and a tiny last step poisons it.
            # A remainder below 1e-6 of the step is rounding of t (one ulp is 3.6e-15 s at t = 30 s) and is not stepped
            dt = jnp.where(rem <= dn, rem, jnp.where(rem < 2 * dn, 0.5 * rem, dn))
            skip = dt <= 1e-6 * dn
            y = ssprk3(self.euler, x, jnp.where(skip, dn, dt))  # computed either way: no host round trip for a branch
            return jax.tree.map(lambda a, b: jnp.where(skip, a, b), x, y)
        return jax.lax.fori_loop(0, steps, step, s)

    progress = 300.0  # seconds of wall time between progress lines in ``run``
    dt_scale = 1.0  # multiplies every step chosen by ``timestep`` (edge-case checks halve and double it)

    def _dt(self, s, cfl=0.3):
        v, dm = self.v, min(self.d[0], self.d[1])  # vertical diffusion is implicit: only the horizontal widths limit
        T, f = self.thermo(s["h"], s["c"])
        F, (lor, buo, mar, gas) = self.force(T, f, s["t"], c=s["c"], U=s["U"])
        nu_max = v["mu"] / v["rho"] + jnp.max(self.eddy(s["U"], f))  # explicit horizontal eddy viscosity and conduction
        # acceleration from rest: body forces per cell width; the surface stress acts through the implicit viscous term, so
        # it is spread over a layer dx thick (on a uniform grid this is the stress on the top cell)
        body = jnp.max(jnp.abs(F - jnp.zeros_like(F).at[:2, :, :, -1].set(mar + gas)) * (f > 0) / jnp.stack([jnp.asarray(x) + 0 * T for x in self.d]))
        a = jnp.maximum(body, jnp.max(jnp.abs(mar + gas)) * self.d[2][-1] / dm**2) / v["rho"] + 1e-9
        rate = sum(jnp.max(jnp.abs(s["U"][i]) / self.d[i]) for i in range(3)) + 1e-6
        return jnp.minimum(jnp.minimum(cfl / rate, jnp.sqrt(cfl / a)), jnp.minimum(0.1 * dm**2 * v["rho"] * v["cp_liq"] / (v["k_liq"] + (nu_max - v["mu"] / v["rho"]) * v["rho"] * v["cp_liq"] / KAYS[0]), 0.1 * dm**2 / nu_max))

    def timestep(self, s, cfl=0.3):
        """Step allowed by advection, by the acceleration from rest, and by explicit diffusion."""
        return float(self._dt_compiled(s, cfl))

    @partial(jax.jit, static_argnums=(0,))
    def _dt_compiled(self, s, cfl):
        return self._dt(s, cfl)

    def run(self, s, time, chunk=200, log=None, watch=None):
        """Advance by ``time`` seconds in chunks of ``chunk`` steps, each step sized for the current state.

        ``watch(s)`` is called with the state after every chunk.
        A chunk that ends non-finite is repeated with half the step (up to three times); ``retries`` counts them."""
        end, scale0 = float(s["t"]) + time, self.dt_scale
        import time as clock
        wall0, steps, shown, capped = clock.time(), 0, clock.time(), False
        while float(s["t"]) < end - 1e-6 * self.dt_scale * self.timestep(s):
            left = int(np.ceil((end - float(s["t"])) / (self.dt_scale * self.timestep(s)))) + 1
            new = self.march(s, min(chunk, max(1, left)), end, self.dt_scale)
            floor = min(0.0, self.v["T_water"] - 500.0)  # no physical run gets below 0 K; slab tests use shifted scales
            bad = not np.isfinite(float(jnp.sum(new["h"])) + float(jnp.sum(new["U"]))) or float(jnp.min(jnp.where(self.metal > 0, self.thermo(new["h"], new["c"])[0], 1e30))) < floor
            if bad:
                if self.dt_scale < scale0 / 8:
                    raise FloatingPointError(self.report_bad(s, new))
                self.dt_scale *= 0.5  # repeat the chunk with half the step
                self.retries = getattr(self, "retries", 0) + 1
                continue
            s, self.dt_scale = new, scale0
            steps += min(chunk, max(1, left))
            if clock.time() - shown > self.progress:  # progress line for long runs (stdout), every ``progress`` seconds of wall time
                shown = clock.time()
                print(f"  t = {float(s['t']):.4f} / {end:.4f} s, {steps} steps, {1e3 * (shown - wall0) / steps:.2f} ms per step", flush=True)
            d = self.diagnose(s)
            if not np.isfinite(d["surface_residual"]):  # the surface iteration itself failed: not the cap, a broken state
                raise FloatingPointError(f"surface balance not finite at t = {d['t']:.6g} s, T_surf_max {d['T_surf_max']:.0f} K")
            if not capped and d["surface_residual"] > 1e-3:  # the surface temperature is at the T_boil + 500 K cap of its bracket
                capped = True  # said once; `surface_residual` in the log carries it from here on
                print(f"warning: surface balance not met from t = {d['t']:.6g} s: relative residual {d['surface_residual']:.3g}, "
                      f"T_surf_max {d['T_surf_max']:.0f} K (no evaporation to limit the surface temperature?)", flush=True)
            if not self.limit_said and d["surface_residual"] > 1e-3 and (hot := self.at_limit(s))[0] > 0:
                self.limit_said = True  # once per pool
                print(f"warning: from t = {d['t']:.6g} s: " + self.limit_text(*hot), flush=True)
            if self.alloy and not self.front_said and self.front(s):
                self.front_said = True  # once per pool
                print(f"warning: from t = {d['t']:.6g} s: " + FRONT_WARNING, flush=True)
            if log is not None:
                log.append(d)
            if watch:
                watch(s)
        return s

    def report_bad(self, s, new):
        """Message naming the time, the first non-finite or negative-temperature field and its cell, and the last good state."""
        msg = [f"pool state became invalid between t = {float(s['t']):.6g} and {float(new['t']):.6g} s (step halved three times)"]
        for k in ("h", "U", "p", "c"):
            a = np.asarray(new[k])
            idx = np.argwhere(~np.isfinite(a))
            if len(idx):
                msg.append(f"{k} non-finite in {len(idx)} cells, first at index {tuple(idx[0])}")
        T = np.asarray(self.thermo(new["h"], new["c"])[0])
        neg = np.argwhere((T < 0) & (np.asarray(self.metal) > 0))
        if len(neg):
            msg.append(f"negative temperature in {len(neg)} cells, first at index {tuple(neg[0])}")
        d = self.diagnose(s)
        msg.append(f"last good state: T_max {d['T_max']:.0f} K, surface max {d['T_surf_max']:.0f} K, u_max {d['u_max']:.3g} m/s, step {self.timestep(s):.3g} s")
        return "; ".join(msg)

    def diagnose(self, s):
        """Monitors of state ``s`` as Python floats. Compiled once per pool: run eagerly, the surface iteration was
        recompiled on every call and each call kept about 25 MB."""
        return {k: float(v) for k, v in self._diagnose(s).items()}

    @partial(jax.jit, static_argnums=(0,))
    def _diagnose(self, s):
        T, f = self.thermo(s["h"], s["c"])
        liq, m = f > 0.99, self.metal > 0
        speed = _root((s["U"] ** 2).sum(0))
        cm = jnp.sum(s["c"] * liq) / jnp.maximum(jnp.sum(liq), 1)
        leak = jnp.max(jnp.stack([jnp.max(jnp.abs(s["uf"][i]) * (_fmin(f, i) < 1e-6)) for i in range(3)]))
        P = [x.sum() * self.d[0] * self.d[1] for x in self.fluxes(T, self.conductivity(T, f, s["U"]), s["t"], par=s.get("par"), c=s["c"])]
        Ts, J = self.evaporated(T, self.conductivity(T, f, s["U"]), s["t"], par=s.get("par"), c=s["c"])
        newton_residual = self._newton_residual  # relative residual of the face balance before the last Newton step
        dV = self.d[0] * self.d[1] * self.d[2]
        P_side = ((self.side * M.radiation(T, self.melting(s["c"])) * dV).sum())
        top = self.metal[..., -1] > 0
        al = J.get("Al", 0.0) if self.film is not None else 0.0
        boil = M.vapour_pressure(Ts, self.vapour(s["c"])) >= 101325.0  # face at or above the boiling point
        sd = lambda w: _root(jnp.sum(w * dV * (s["c"] - jnp.sum(w * dV * s["c"]) / jnp.maximum(jnp.sum(w * dV), 1e-30)) ** 2) / jnp.maximum(jnp.sum(w * dV), 1e-30))
        fs = {} if "eta" not in s else dict(eta_min=jnp.min(s["eta"]), eta_max=jnp.max(s["eta"]), eta_over_H=jnp.max(jnp.abs(s["eta"])) / self.g["H"],
                                            slope=jnp.max(_root(sum(a**2 for a in jnp.gradient(s["eta"], self.d[0])))))  # small-amplitude model: both << 1
        if self.v.get("h_liquid") is not None:  # solid layer from the base face, mean over the base; ``skull_mean`` sums whole cells
            Tb = self.hearth(T, self.conductivity(T, f, s["U"]), s.get("par"), s["c"])[1]
            fs = fs | dict(skull_face=(self.solid_layer(T, Tb, s["c"] if self.alloy else None) * self.metal[..., 0]).sum() / self.metal[..., 0].sum())
        return fs | dict(t=(s["t"]), P_arc=P[0], P_rad=P[1], P_hearth=P[2], P_side=P_side, H_total=((s["h"] * self.metal * dV).sum() * self.v["rho"]),
                    melt_fraction=((f * dV).sum() / (self.metal * dV).sum()), u_surface=(jnp.max(speed[..., -1] * liq[..., -1])), T_max=(jnp.max(jnp.where(m, T, 0))),
                    T_surf_mean=((Ts * self.metal[..., -1]).sum() / self.metal[..., -1].sum()), T_surf_max=(jnp.max(jnp.where(self.metal[..., -1] > 0, Ts, 0))), surface_residual=newton_residual,
                    al_loss_kg_s=((al * top).sum() * self.d[0] * self.d[1]), boil_fraction=((boil * top).sum() / top.sum()),
                    u_max=(jnp.max(speed * liq)), u_rms=_root(jnp.sum(speed**2 * liq) / jnp.maximum(jnp.sum(liq), 1)),
                    cov=_root(jnp.sum((s["c"] - cm) ** 2 * liq) / jnp.maximum(jnp.sum(liq), 1)) / jnp.maximum(cm, 1e-30),
                    c_mean=(jnp.sum(self.metal * dV * s["c"]) / jnp.sum(self.metal * dV)), c_sd=sd(self.metal), c_sd_liquid=sd(liq * 1.0),
                    skull_mean=(((1 - f) * self.metal * self.d[2]).sum() / self.metal[..., 0].sum()), leak=leak,
                    div=jnp.max(jnp.abs(sum(jnp.diff(s["uf"][i], axis=i) / self.d[i] for i in range(3)))))
