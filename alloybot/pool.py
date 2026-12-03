"""Arc-melted button on a water-cooled copper hearth: heat balance and 3-D melt-pool flow.

SI units throughout. ``heat_balance`` is the one-dimensional steady balance. ``Pool`` solves, on a
uniform Cartesian grid holding a cylindrical button, the enthalpy equation with melting, the
incompressible momentum equation with buoyancy, Marangoni stress and the Lorentz force J x B
(J from the potential problem, B from all currents by Biot-Savart), and a passive tracer.
Advection uses the Koren limiter with SSP-RK3; the solid is held by Darcy damping
(Voller & Prakash 1987) and an incremental-pressure projection on face velocities.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from scipy import ndimage
from solvax import fast_diagonal, flux_form_operator

from . import metal as M

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------- zeroth-order balance
def captured_fraction(R, r_foot, sigma, n=400):
    """Fraction of a unit Gaussian of radius ``sigma`` centred ``r_foot`` off axis that lands on r < R."""
    x = (np.arange(n) + 0.5) * 2 * R / n - R
    X, Y = np.meshgrid(x, x, indexing="ij")
    w = np.exp(-((X - r_foot) ** 2 + Y**2) / (2 * sigma**2)) / (2 * np.pi * sigma**2)
    return float(w[X**2 + Y**2 <= R**2].sum() * (2 * R / n) ** 2)


def heat_balance(R, H, current, nusselt=np.inf, r_foot=2.5e-3, **over):
    """Steady 1-D balance of a button of radius R and height H under total ``current``.

    Arc power eta*V*I, less the part missing the button and surface radiation, crosses a liquid layer
    of conductivity ``nusselt``*k_liq (inf: well mixed), a solid skull and the contact conductance.
    Returns the skull thickness, melt fraction, surface and base temperatures and powers. ``boils`` marks
    a surface temperature above the boiling point, where the balance needs evaporation and is not valid.
    """
    v = {**M.V, **over}
    A, Tm = np.pi * R**2, 0.5 * (v["T_sol"] + v["T_liq"])
    P_in = v["arc_efficiency"] * v["arc_voltage"] * current * captured_fraction(R, r_foot, v["sigma_q"])
    ks = 0.5 * (v["k_300"] + v["k_sol"])

    def solve(Ts):
        q = (P_in - v["emissivity"] * M.SB * (Ts**4 - v["T_water"] ** 4) * A) / A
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
                P_rad=P_in - q * A, P_hearth=q * A, q=q, boils=bool(lo > M.T_BOIL))


# ---------------------------------------------------------------- geometry and fields
def grid(R, H, n=40, margin=1.1):
    """Box of half-width margin*R and height H with n cells across and cells as cubic as H allows.

    ``margin`` below 0.7 puts the whole box inside the cylinder (all cells metal), for slab tests.
    """
    L = margin * R
    dx = 2 * L / n
    nz = max(4, round(H / dx))
    x, z = -L + (np.arange(n) + 0.5) * dx, (np.arange(nz) + 0.5) * H / nz
    X, Y, Z = np.meshgrid(x, x, z, indexing="ij")
    return dict(n=(n, n, nz), d=(dx, dx, H / nz), x=x, z=z, X=X, Y=Y, Z=Z, R=R, H=H, metal=X**2 + Y**2 <= R**2)


def electrodes(H, n=4, r_tip=6e-3, tilt=35.0, gap=5e-3, rod=0.1):
    """Tips ``gap`` above the surface on radius ``r_tip``; the arc continues the rod axis to its foot."""
    phi = np.pi / 4 + 2 * np.pi * np.arange(n) / n
    th, r = (np.deg2rad(tilt), r_tip) if n > 1 else (0.0, 0.0)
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
    Jh = np.fft.rfftn(J, s=[2 * k for k in n], axes=(1, 2, 3))
    Bh = np.stack([Jh[1] * Kh[2] - Jh[2] * Kh[1], Jh[2] * Kh[0] - Jh[0] * Kh[2], Jh[0] * Kh[1] - Jh[1] * Kh[0]])
    return 1e-7 * np.prod(d) * np.fft.irfftn(Bh, s=[2 * k for k in n], axes=(1, 2, 3))[:, : n[0], : n[1], : n[2]]


def em_basis(g, el, sigma_j, sigma_e, ret=0.1):
    """Current density and magnetic field in the button per ampere in each electrode.

    Each anode spot is a Gaussian of radius sigma_j on the metal surface; the base is an equipotential
    (copper is 100 times more conducting). The circuit is closed without sources: above the surface the
    spot continues as a column along the rod axis up to the tip and then as the rod; below the base
    the current continues straight down through 2R of copper and then as a line on the axis.
    """
    (nx, ny, nz), (dx, dy, dz), metal = g["n"], g["d"], g["metal"]
    widths = tuple(np.full(k, h) for k, h in zip(g["n"], g["d"]))
    cond = np.where(metal, sigma_e, 1e-6 * sigma_e)
    op = flux_form_operator(widths, ("neumann", "neumann", ("dirichlet", "neumann")), jnp.asarray(cond), 0.0, 1.0)
    hm = lambda a, b: 2 * a * b / (a + b)
    P = np.stack([g["X"], g["Y"], g["Z"]], -1)
    nb = round(2 * g["R"] / dz)
    Js, Bs = [], []
    for tip, foot, top in zip(el["tip"], el["foot"], el["top"]):
        w = np.exp(-((g["X"][..., 0] - foot[0]) ** 2 + (g["Y"][..., 0] - foot[1]) ** 2) / (2 * sigma_j**2)) * metal[..., 0]
        w /= max(w.sum(), 1e-300) * dx * dy
        rhs = np.zeros(g["n"])
        rhs[..., -1] = w * dx * dy
        phi = np.asarray(op.solve(jnp.asarray(rhs), rtol=1e-11, max_steps=5000)[0])
        fx = np.zeros((nx + 1, ny, nz)); fy = np.zeros((nx, ny + 1, nz)); fz = np.zeros((nx, ny, nz + 1))
        fx[1:-1] = -hm(cond[1:], cond[:-1]) * (phi[1:] - phi[:-1]) / dx
        fy[:, 1:-1] = -hm(cond[:, 1:], cond[:, :-1]) * (phi[:, 1:] - phi[:, :-1]) / dy
        fz[..., 1:-1] = -hm(cond[..., 1:], cond[..., :-1]) * (phi[..., 1:] - phi[..., :-1]) / dz
        fz[..., 0], fz[..., -1] = -cond[..., 0] * phi[..., 0] / (0.5 * dz), -w
        J = np.stack([0.5 * (fx[1:] + fx[:-1]), 0.5 * (fy[:, 1:] + fy[:, :-1]), 0.5 * (fz[..., 1:] + fz[..., :-1])])
        nt, slope = round((tip[2] - g["H"]) / dz), (tip - foot) / (tip[2] - foot[2])
        Je = np.zeros((3, nx, ny, nb + nz + nt))
        Je[:, ..., nb : nb + nz], Je[2, ..., :nb] = J, fz[..., :1]
        for m in range(nt):  # the column: the surface spot displaced along the rod axis
            col = -ndimage.shift(w, slope[:2] * (m + 0.5) * dz / dx, order=1)
            Je[:, ..., nb + nz + m] = slope[:, None, None] * col
        end = foot + slope * nt * dz
        B = segment_B(P, top, end) + segment_B(P, np.array([0, 0, -nb * dz]), np.array([0, 0, -nb * dz - ret]))
        Js.append(J); Bs.append(np.moveaxis(B, -1, 0) + biot_savart(Je, g["d"])[..., nb : nb + nz])
    return np.stack(Js), np.stack(Bs)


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

        def face(c, a, b):  # c + phi(r)/2 (c - upwind), r = b/a
            r = b / jnp.where(jnp.abs(a) > 1e-300, a, 1e-300)
            return c + 0.5 * jnp.clip(jnp.minimum(2 * r, (1 + 2 * r) / 3), 0.0, 2.0) * a

        F = u * jnp.where(u > 0, face(qm1, qm1 - qm2, q0 - qm1), face(q0, q0 - q1, qm1 - q0))
        out = out + jnp.moveaxis(jnp.diff(F, axis=0), 0, ax) / d[ax]
    return out


def diffuse(q, k, d):
    """Divergence of k grad q with harmonic face coefficients and no flux through the box."""
    out = 0.0
    for ax in range(3):
        lo, hi = (lambda a: jnp.take(a, jnp.arange(a.shape[ax] - 1), axis=ax)), (lambda a: jnp.take(a, jnp.arange(1, a.shape[ax]), axis=ax))
        kf = 2 * lo(k) * hi(k) / (lo(k) + hi(k) + 1e-300)
        F = kf * (hi(q) - lo(q)) / d[ax]
        z = 0 * _take(F, 0, ax)
        out = out + jnp.diff(jnp.concatenate([z, F, z], ax), axis=ax) / d[ax]
    return out


def laplacian(q, bc, d):
    """Laplacian with ghost = bc*edge value per side: -1 a wall where q vanishes, +1 zero gradient."""
    out = 0.0
    for ax in range(3):
        qp = jnp.concatenate([bc[ax][0] * _take(q, 0, ax), q, bc[ax][1] * _take(q, -1, ax)], ax)
        out = out + jnp.diff(qp, 2, axis=ax) / d[ax] ** 2
    return out


def ssprk3(euler, s, dt):
    """Shu-Osher third-order step of a pytree state with the forward-Euler map ``euler``."""
    mix = lambda a, x, b, y: jax.tree.map(lambda p, q: a * p + b * q, x, y)
    s1 = euler(s, dt)
    s2 = mix(0.75, s, 0.25, euler(s1, dt))
    return mix(1 / 3, s, 2 / 3, euler(s2, dt))


# ---------------------------------------------------------------- the pool
class Pool:
    """Button of radius R and height H under ``currents(t)`` amperes in the electrodes ``el``.

    ``tau(t)`` optionally returns the gas shear stress (2, nx, ny) on the surface. ``flow=False``
    solves conduction and melting only; ``frozen=True`` holds the temperature field. Properties default to :mod:`alloybot.metal`.
    """

    def __init__(self, R, H, el, currents, n=40, tau=None, flow=True, D=5e-9, margin=1.1, frozen=False, sweeps=2, **over):
        v = self.v = {**M.V, **over}
        g = self.g = grid(R, H, n, margin)
        self.d, self.metal, self.flow, self.frozen = g["d"], jnp.asarray(g["metal"], float), flow, frozen
        self.currents, self.tau, self.D, self.sweeps = currents, tau, D, sweeps
        self.pois = fast_diagonal(tuple(np.full(k, h) for k, h in zip(g["n"], g["d"])), ("neumann",) * 3)
        Jb, Bb = em_basis(g, el, v["sigma_j"], v["sigma_e"])
        self.Jb, self.Bb = jnp.asarray(Jb), jnp.asarray(Bb)
        X2, Y2 = g["X"][..., 0], g["Y"][..., 0]
        self.qb = jnp.asarray(np.stack([
            v["arc_efficiency"] * v["arc_voltage"] / (2 * np.pi * v["sigma_q"] ** 2)
            * np.exp(-((X2 - f[0]) ** 2 + (Y2 - f[1]) ** 2) / (2 * v["sigma_q"] ** 2)) * g["metal"][..., 0] for f in el["foot"]]))
        self.hs = v["cp_sol"] * v["T_sol"]
        self.hl = self.hs + v["latent"] + 0.5 * (v["cp_sol"] + v["cp_liq"]) * (v["T_liq"] - v["T_sol"])

    def thermo(self, h):
        """Temperature and liquid fraction from the specific enthalpy."""
        v = self.v
        f = jnp.clip((h - self.hs) / (self.hl - self.hs), 0.0, 1.0)
        T = jnp.where(h < self.hs, h / v["cp_sol"], jnp.where(h < self.hl, v["T_sol"] + f * (v["T_liq"] - v["T_sol"]), v["T_liq"] + (h - self.hl) / v["cp_liq"]))
        return T, f * self.metal

    def enthalpy(self, T):
        v = self.v
        return jnp.where(T < v["T_sol"], v["cp_sol"] * T, self.hl + v["cp_liq"] * (T - v["T_liq"]))

    def init(self, T0=300.0):
        n = self.g["n"]
        z = jnp.zeros(n)
        uf = (jnp.zeros((n[0] + 1, n[1], n[2])), jnp.zeros((n[0], n[1] + 1, n[2])), jnp.zeros((n[0], n[1], n[2] + 1)))
        return dict(U=jnp.zeros((3, *n)), uf=uf, p=z, h=self.enthalpy(T0 + z), c=z, t=jnp.zeros(()))

    def force(self, T, f, t):
        """Lorentz, buoyancy and surface-stress force density, N/m^3, and its three parts' maxima."""
        v, (dx, dy, dz) = self.v, self.d
        I = self.currents(t)
        lor = jnp.cross(jnp.tensordot(I, self.Jb, 1), jnp.tensordot(I, self.Bb, 1), axis=0)
        buo = v["rho"] * M.G * v["beta"] * (T - v["T_liq"]) * f
        Ts = T[..., -1]
        sx, sy = v["dgamma_dT"] * jnp.gradient(Ts, dx, axis=0), v["dgamma_dT"] * jnp.gradient(Ts, dy, axis=1)
        if self.tau is not None:
            sx, sy = sx + self.tau(t)[0], sy + self.tau(t)[1]
        fl = f[..., -1] * jnp.roll(f[..., -1], 1, 0) * jnp.roll(f[..., -1], -1, 0) * jnp.roll(f[..., -1], 1, 1) * jnp.roll(f[..., -1], -1, 1)
        F = lor.at[2].add(buo).at[0, :, :, -1].add(sx * fl / dz).at[1, :, :, -1].add(sy * fl / dz)
        return F, (lor * f, buo, jnp.stack([sx, sy]) * fl / dz)

    def damping(self, f, dt):
        """Implicit Darcy factor: 1 in the liquid, 0 in the solid and outside the button."""
        return 1 / (1 + dt * self.v["darcy"] * (1 - f) ** 2 / (f**3 + 1e-3) / self.v["rho"])

    def conductivity(self, T, f):
        v = self.v
        ks = v["k_300"] + (v["k_sol"] - v["k_300"]) * jnp.clip((T - 300) / (v["T_sol"] - 300), 0, 1)
        return jnp.where(self.metal > 0, ks + f * (v["k_liq"] - ks), 0.0)

    def fluxes(self, T, k, t):
        """Arc heating, radiation and hearth loss, W/m^2, on the top and base faces."""
        v = self.v
        arc = jnp.tensordot(self.currents(t), self.qb, 1)
        rad = v["emissivity"] * M.SB * (T[..., -1] ** 4 - v["T_water"] ** 4) * self.metal[..., -1]
        base = (T[..., 0] - v["T_water"]) / (1 / v["h_contact"] + 0.5 * self.d[2] / jnp.maximum(k[..., 0], 1e-9)) * self.metal[..., 0]
        return arc, rad, base

    def euler(self, s, dt):
        v, d, (dx, dy, dz) = self.v, self.d, self.d
        rho, nu = v["rho"], v["mu"] / v["rho"]
        T, f = self.thermo(s["h"])
        k = self.conductivity(T, f)
        arc, rad, base = self.fluxes(T, k, s["t"])
        q = diffuse(T, k, d).at[..., -1].add((arc - rad) / dz).at[..., 0].add(-base / dz)
        U, uf, p = s["U"], s["uf"], s["p"]
        if self.flow:
            F, _ = self.force(T, f, s["t"])
            bcs = [((-1.0, -1.0),) * 2 + ((-1.0, 1.0),)] * 2 + [((-1.0, -1.0),) * 3]
            Us = jnp.stack([U[i] + dt * (-advect(U[i], uf, d) + nu * laplacian(U[i], bcs[i], d) + (F[i] - _cavg(_fgrad(p, i, d[i]), i)) / rho) for i in range(3)])
            damp = self.damping(f, dt)
            gate = [_fmin(damp, i) for i in range(3)]
            Us = Us * damp
            uf2 = [_favg(Us[i], i) for i in range(3)]
            for _ in range(self.sweeps):  # alternate: close the faces of the solid, then remove the divergence
                uf2 = [uf2[i] * gate[i] for i in range(3)]
                dp = self.pois.solve(-(rho / dt) * sum(jnp.diff(uf2[i], axis=i) / d[i] for i in range(3)))
                gp = [_fgrad(dp, i, d[i]) for i in range(3)]
                Us, p = (Us - dt / rho * jnp.stack([_cavg(gp[i], i) for i in range(3)])) * damp, p + dp
                uf2 = [uf2[i] - dt / rho * gp[i] for i in range(3)]
            U, uf2 = Us, tuple(uf2)
        else:
            uf2 = uf
        h = s["h"] if self.frozen else s["h"] + dt * (-advect(s["h"], uf, d) + q / rho)
        c = s["c"] + dt * (-advect(s["c"], uf, d) + diffuse(s["c"], self.D * f, d))
        return dict(U=U, uf=uf2, p=p, h=h, c=c, t=s["t"] + dt)

    @partial(jax.jit, static_argnums=(0, 3))
    def advance(self, s, dt, steps):
        return jax.lax.fori_loop(0, steps, lambda i, x: ssprk3(self.euler, x, dt), s)

    def timestep(self, s, cfl=0.3):
        """Step allowed by advection, by the acceleration from rest, and by explicit diffusion."""
        v, dm = self.v, min(self.d)
        T, f = self.thermo(s["h"])
        a = float(jnp.max(jnp.abs(self.force(T, f, s["t"])[0]) * (f > 0))) / v["rho"] + 1e-9
        u = float(jnp.max(jnp.abs(s["U"]))) + 1e-6
        return min(cfl * dm / u, np.sqrt(cfl * dm / a), 0.1 * dm**2 * v["rho"] * v["cp_liq"] / v["k_liq"], 0.1 * dm**2 * v["rho"] / v["mu"])

    def run(self, s, time, chunk=200, log=None):
        """Advance by ``time`` seconds in chunks of fixed step, re-evaluating the step between chunks."""
        end = float(s["t"]) + time
        while float(s["t"]) < end - 1e-12:
            dt = self.timestep(s)
            s = self.advance(s, dt, min(chunk, max(1, int(np.ceil((end - float(s["t"])) / dt)))))
            if log is not None:
                log.append(self.diagnose(s))
        return s

    def diagnose(self, s):
        T, f = self.thermo(s["h"])
        liq, m = f > 0.99, self.metal > 0
        speed = jnp.sqrt((s["U"] ** 2).sum(0))
        cm = jnp.sum(s["c"] * liq) / jnp.maximum(jnp.sum(liq), 1)
        leak = max(float(jnp.max(jnp.abs(s["uf"][i]) * (_fmin(f, i) < 1e-6))) for i in range(3))
        P = [float(x.sum() * self.d[0] * self.d[1]) for x in self.fluxes(T, self.conductivity(T, f), s["t"])]
        return dict(t=float(s["t"]), P_arc=P[0], P_rad=P[1], P_hearth=P[2], H_total=float((s["h"] * self.metal).sum() * self.v["rho"] * np.prod(self.d)), melt_fraction=float(f.sum() / self.metal.sum()), T_max=float(jnp.max(jnp.where(m, T, 0))),
                    T_surf_mean=float((T[..., -1] * self.metal[..., -1]).sum() / self.metal[..., -1].sum()),
                    u_max=float(jnp.max(speed * liq)), u_rms=float(jnp.sqrt(jnp.sum(speed**2 * liq) / jnp.maximum(jnp.sum(liq), 1))),
                    cov=float(jnp.sqrt(jnp.sum((s["c"] - cm) ** 2 * liq) / jnp.maximum(jnp.sum(liq), 1)) / jnp.maximum(cm, 1e-30)),
                    skull_mean=float(((1 - f) * self.metal).sum(-1).sum() * self.d[2] / self.metal[..., 0].sum()), leak=leak,
                    div=float(max(jnp.max(jnp.abs(sum(jnp.diff(s["uf"][i], axis=i) / self.d[i] for i in range(3)))), 0.0)))
