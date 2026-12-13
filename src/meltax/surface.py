"""Liquid surface height eta(x, y) under a normal load: gravity, surface tension, fixed volume.

Sign convention: eta is up, the load p (arc pressure, recoil) pushes down, and the static balance is
    rho g eta - sigma div(grad eta / sqrt(1 + |grad eta|^2)) = p0 - p,
with p0 the Lagrange multiplier of the volume constraint sum(eta) dA = volume. The dynamic counterpart, the
pressure on the fixed top plane, is ``plane_pressure``. Fields live on cell centres of width dx; ``mask`` marks the
liquid columns. The edge of the mask is pinned (eta = 0 half a cell outside the last liquid cell); the box walls are
pinned too (``wall="pinned"``) or free with a 90 degree contact angle (``wall="free"``).
"""
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import cg, gmres

jax.config.update("jax_enable_x64", True)


def _div(e, m, dx, wall="pinned", N=None):
    """div(grad e / N) with e = 0 outside the mask, faces between two liquid cells or a liquid cell and the pinned
    edge (half a cell away). N (cell values) is averaged to the faces; None means one."""
    out = 0.0
    em, mm = jnp.pad(e * m, 1), jnp.pad(m, 1, constant_values=-1.0)  # -1 marks the box wall
    Nm = jnp.pad(jnp.ones_like(e) if N is None else N, 1, mode="edge")
    for ax in (0, 1):
        cut = lambda a, s: jax.lax.slice_in_dim(a, s, a.shape[ax] - 1 + s, axis=ax)
        a = [jax.lax.slice_in_dim(x, 1, x.shape[1 - ax] - 1, axis=1 - ax) for x in (em, mm, Nm)]
        (el, eh), (ml, mh), (Nl, Nh) = ((cut(x, 0), cut(x, 1)) for x in a)
        both, one = (ml > 0) & (mh > 0), ((ml > 0) ^ (mh > 0)) & (ml >= 0) & (mh >= 0)
        if wall == "pinned":
            one = one | (((ml > 0) & (mh < 0)) | ((ml < 0) & (mh > 0)))
        F = jnp.where(both, 1.0, jnp.where(one, 2.0, 0.0)) * (eh - el) / dx / (0.5 * (Nl + Nh))
        out = out + jnp.diff(F, axis=ax) / dx
    return out * m


def curvature(e, m, dx, wall="pinned"):
    """div(grad e / sqrt(1 + |grad e|^2)), the sum of principal curvatures (positive for a trough)."""
    ep = jnp.pad(e * m, 1)
    gx, gy = jnp.gradient(ep, dx)
    N = jnp.sqrt(1 + gx**2 + gy**2)[1:-1, 1:-1]
    return _div(e, m, dx, wall, N)


def plane_pressure(eta, load, mask, dx, rho, sigma, g=9.81, wall="free"):
    """Pressure on the plane z = 0 below a surface eta, less the hydrostatic part: rho g eta - sigma lap(eta) + load."""
    return rho * g * eta - sigma * _div(eta, mask, dx, wall) + load


def static_shape(p, mask, dx, rho, sigma, g=9.81, volume=0.0, wall="pinned", tol=1e-11, iterations=60):
    """Equilibrium height under the load p (Pa), with liquid volume ``volume`` (m^3) above z = 0.

    Fixed point on the linear capillary-gravity operator A = rho g - sigma lap (conjugate gradients), the nonlinear
    curvature lagged; differentiable by the implicit function theorem (jax.lax.custom_root, GMRES on the tangent).
    Converges while the slope stays well below one. Returns eta and a dict with p0, the largest slope and the fixed-point
    residual; a pool solver on a fixed top plane is consistent to first order in eta/H and in the slope."""
    m, dA = jnp.asarray(mask, float), dx * dx

    def update(e, th):  # one fixed-point step: the new eta and p0
        p, rho, sigma, g, volume = th
        A = lambda x: m * (rho * g * x - sigma * _div(x, m, dx, wall)) + (1 - m) * x
        inv = lambda b: cg(A, b * m, tol=1e-14, maxiter=4 * sum(mask.shape))[0]
        e1, e2 = inv(-p + sigma * (curvature(e, m, dx, wall) - _div(e, m, dx, wall))), inv(m)
        p0 = (volume / dA - jnp.sum(e1 * m)) / jnp.sum(e2 * m)
        return (e1 + p0 * e2) * m, p0

    @jax.custom_vjp
    def root(th):
        step = lambda c: (c[0] + 1, update(c[1], th)[0], c[1])
        go = lambda c: (c[0] < iterations) & (jnp.max(jnp.abs(c[1] - c[2])) > tol * (jnp.max(jnp.abs(c[1])) + 1e-30))
        return jax.lax.while_loop(go, step, step((0, jnp.zeros_like(th[0]), jnp.zeros_like(th[0]))))[1]

    def bwd(res, ct):  # (I - d update/d eta)^T lam = ct, then the parameter cotangent of update at the root
        _, vjp = jax.vjp(lambda e, th: update(e, th)[0], *res)
        lam = gmres(lambda x: x - vjp(x)[0], ct, tol=1e-13, restart=30, maxiter=5)[0]
        return (vjp(lam)[1],)

    th_ = (jnp.asarray(p, float), *(jnp.asarray(x, float) for x in (rho, sigma, g, volume)))
    root.defvjp(lambda th: (lambda e: (e, (e, th)))(root(th)), bwd)
    eta = root(th_)
    new, p0 = update(eta, th_)
    gx, gy = jnp.gradient(jnp.pad(eta, 1), dx)
    return eta, dict(p0=p0, slope=jnp.max(jnp.hypot(gx, gy)), residual=jnp.max(jnp.abs(new - eta)))
