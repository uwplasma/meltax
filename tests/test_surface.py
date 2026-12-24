import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import i0, i1, k0, k1

from meltax import surface as S

RHO, SIG, G = 4100.0, 1.5, 9.81  # Ti-like liquid; capillary length 6.1 mm


def disk(n, R=5e-3):
    dx = 2 * R / n
    x = -R + (np.arange(n) + 0.5) * dx
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.hypot(X, Y), dx


def bessel_top_hat(r, P, a, R):
    """rho g eta - sigma lap eta = p0 - P [r < a], eta(R) = 0, zero volume: I0/K0 inside and out, matched at r = a."""
    l, c = np.sqrt(SIG / (RHO * G)), RHO * G
    # unknowns A (inner I0), B, C (outer I0, K0), p0
    M = np.array([[i0(a / l), -i0(a / l), -k0(a / l), 1 / c - 1 / c],
                  [i1(a / l), -i1(a / l), k1(a / l), 0.0],
                  [0.0, i0(R / l), k0(R / l), 1 / c],
                  [l * a * i1(a / l), l * (R * i1(R / l) - a * i1(a / l)), -l * (R * k1(R / l) - a * k1(a / l)), R**2 / (2 * c)]])
    rhs = np.array([P / c, 0.0, 0.0, P * a**2 / (2 * c)])
    A, B, C, p0 = np.linalg.solve(M, rhs)
    return np.where(r < a, (p0 - P) / c + A * i0(r / l), p0 / c + B * i0(r / l) + C * k0(r / l))


def test_small_load_matches_the_bessel_solution_on_a_pinned_disk():
    r, dx = disk(96)
    p = 1e-3 * (r < 2e-3)  # tiny load: linear regime
    eta, info = S.static_shape(jnp.asarray(p), r < 5e-3, dx, RHO, SIG, G)
    exact = bessel_top_hat(r, 1e-3, 2e-3, 5e-3) * (r < 5e-3)
    err = np.max(np.abs(eta - exact)) / np.max(np.abs(exact))
    print("bessel rel err", err)
    assert err < 0.03


def test_volume_is_conserved_and_order_two_on_a_square():
    sols = []
    for n in (16, 32, 64):
        L = 6e-3
        dx = L / n
        x = (np.arange(n) + 0.5) * dx
        X, Y = np.meshgrid(x, x, indexing="ij")
        p = 600.0 * np.exp(-((X - L / 2) ** 2 + (Y - L / 2) ** 2) / (2 * 1e-3**2))
        eta, info = S.static_shape(jnp.asarray(p), np.ones((n, n), bool), dx, RHO, SIG, G, volume=1e-10)
        assert abs(float(jnp.sum(eta)) * dx * dx - 1e-10) < 1e-9 * 1e-10
        sols.append(np.asarray(eta))
    # cell centres of the coarse grid are averages of 2x2 fine cells: compare block means
    coarse = lambda a: a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
    e1 = np.max(np.abs(sols[0] - coarse(sols[1])))
    e2 = np.max(np.abs(sols[1] - coarse(sols[2])))
    print("orders", np.log2(e1 / e2))
    assert np.log2(e1 / e2) > 1.8


def test_gradients_match_finite_differences():
    r, dx = disk(32)
    mask = r < 5e-3

    def depth(amp, sig):
        p = amp * jnp.exp(-(jnp.asarray(r) ** 2) / (2 * 1.2e-3**2))
        return -jnp.min(S.static_shape(p, mask, dx, RHO, sig, G)[0])

    g = jax.grad(depth, argnums=(0, 1))(800.0, SIG)
    for i, (x, h) in enumerate(((800.0, 1.0), (SIG, 1e-3))):
        args = [800.0, SIG]
        fd = []
        for s in (1, -1):
            args[i] = x + s * h
            fd.append(float(depth(*args)))
        fd = (fd[0] - fd[1]) / (2 * h)
        print("grad", float(g[i]), fd)
        assert abs(float(g[i]) - fd) < 1e-5 * abs(fd)


def tank(W, H, n, nu, load=True):
    from meltax import pool as P
    return P.Pool(W, H, P.electrodes(H, n=1), lambda t: jnp.zeros(1), n=n, ny=2, slip_y=(0, 1), margin=0.5, frozen=True, forces=(),
                  film=None, free_surface=load, rho=RHO, gamma=SIG, mu=nu * RHO, T_sol=200.0, T_liq=250.0)


def test_standing_wave_frequency_decay_and_volume():
    """Fundamental of a 2 cm wide, 1 cm deep tank with free-slip side walls: omega^2 = (g k + sigma k^3/rho) tanh(k H)."""
    W, H, nu = 2e-2, 1e-2, 1e-4
    pool = tank(W, H, 32, nu)
    k = np.pi / W
    mode = np.cos(k * (pool.g["x"] + W / 2))[:, None] * np.ones((1, 2))
    s = dict(pool.init(1000.0), eta=jnp.asarray(1e-5 * mode))
    om = np.sqrt((G * k + SIG * k**3 / RHO) * np.tanh(k * H))
    dt, ts, a = 2 * np.pi / om / 400, [0.0], [1e-5]
    for _ in range(60):
        s = pool.advance(s, dt, 20)
        ts.append(float(s["t"])), a.append(float(np.sum(np.asarray(s["eta"]) * mode) / np.sum(mode**2)))
    from scipy.optimize import curve_fit
    (a0, gam, w, ph), _ = curve_fit(lambda t, a0, gam, w, ph: a0 * np.exp(-gam * t) * np.cos(w * t + ph), ts, a, p0=[1e-5, 1.0, om, 0.0])
    print("omega rel", w / om - 1, "decay / 2 nu k^2", gam / (2 * nu * k**2), "volume", float(jnp.sum(s["eta"])) / 1e-5)
    assert abs(w / om - 1) < 0.03 and 0.5 < gam / (2 * nu * k**2) < 2.0
    assert abs(float(jnp.sum(s["eta"]))) < 1e-12 * 1e-5 * mode.size


def test_relaxes_to_the_static_shape_under_a_steady_load():
    W, H, nu, n = 1e-2, 5e-3, 5e-4, 16
    x = (np.arange(n) + 0.5) * W / n - W / 2
    p = jnp.asarray(5.0 * np.exp(-x**2 / (2 * 1.5e-3**2))[:, None] * np.ones((1, 2)))
    pool = tank(W, H, n, nu, load=lambda t: p)
    s = pool.advance(pool.init(1000.0), 1e-4, 1500)
    ref = S.static_shape(p, np.ones((n, 2), bool), W / n, RHO, SIG, G, wall="free")[0]
    err = float(jnp.max(jnp.abs(s["eta"] - ref)) / jnp.max(jnp.abs(ref)))
    print("relax rel err", err, "volume", float(jnp.sum(s["eta"]) / jnp.max(jnp.abs(ref))))
    assert err < 1e-3 and abs(float(jnp.sum(s["eta"]))) < 1e-10 * float(jnp.max(jnp.abs(ref)))


def test_free_top_solve_has_forward_and_reverse_derivatives():
    n, dt, h = (4, 4, 5), 1e-3, 1e-7
    solve = S.free_top_projector(n, 1e-3, np.full(5, 1e-3), np.full(4, 1e-3), RHO, SIG)
    b, B = jnp.asarray(np.random.default_rng(0).normal(size=n)), jnp.ones(n[:2]).at[0].set(3.0)
    norm = lambda dt: jnp.sum(solve(b, B, dt)[0] ** 2)  # dt is in the matrix and in the right-hand side
    fd = float(norm(dt + h) - norm(dt - h)) / (2 * h)
    forward, back = float(jax.jvp(norm, (dt,), (1.0,))[1]), float(jax.grad(norm)(dt))
    assert abs(fd) > 0 and (forward, back) == pytest.approx((fd, fd), rel=1e-6), (forward, back, fd)
