"""Derivatives of the arc solver against central finite differences of the solver itself."""
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meltax.arc import Arc, _solve_adjoint, advance, arc_grid, block, fields, initial, linearise, ring, sensitivity, setup, solve, step, uniform, window_gradient, with_par

TINY = uniform((16, 16, 14), (0.016, 0.016, 0.014))


def _fd(cfg, k, h, f, i=0):
    """Central difference of the dict f(cfg) in entry i of the field k."""
    out = []
    for sg in (1, -1):
        v = np.asarray(getattr(cfg, k), float).copy()
        v.flat[i] += sg * h
        out.append(f(replace(cfg, **{k: tuple(v) if v.ndim else float(v)})))
    return {q: (out[0][q] - out[1][q]) / (2 * h) for q in out[0]}


def test_tangents_of_one_field_update_and_one_step_match_finite_differences():
    cfg = Arc(edges=TINY, rtol=1e-12, pcg_steps=4000)
    par = dict(currents=(200.0,), t_anode=1000.0, radiation_scale=1.0, electron_enthalpy=1.0, sigma_floor=1.0, j_max=1.2e8)
    geo, lin = linearise(cfg, par)
    s, _ = advance(cfg, geo, initial(geo), 20)

    def outputs(c, g):  # through both PCG solves (potential, pressure) and the Biot-Savart field
        em = fields(c, g, s.T, s.phi)
        s1, _ = step(c, g, s, em)
        return dict(volts=em["volts"], B=jnp.sum(em["B"] ** 2), T=jnp.sum(s1.T**2), u=jnp.sum(s1.u**2), p=jnp.sum((g["gasmask"] * s1.p) ** 2))  # p in the rods is not defined
    p0 = lin[0]
    for k in par:
        tangent = {q: jnp.zeros_like(v) for q, v in p0.items()} | {k: jnp.ones_like(p0[k])}
        _, d = jax.jvp(lambda p: outputs(*with_par(cfg, geo, lin, p)), (p0,), (tangent,))
        fd = _fd(cfg, k, 1e-4 * abs(np.ravel(par[k])[0]), lambda c: outputs(c, setup(c)))
        for q in d:
            scale = max(abs(float(d[q])), 1e-9 * max(abs(float(v)) for v in d.values()))
            # sigma_floor enters through max(sigma, floor): the step of 1e-4 crosses cells at the kink
            assert abs(float(d[q]) - float(fd[q])) <= (1e-4 if k == "sigma_floor" else 1e-5) * scale, (k, q, float(d[q]), float(fd[q]))


def test_derivatives_are_linear_in_the_tangent_and_the_cotangent():
    """An objective in other units has the same derivative: the solves of the derivatives do not start from the fields."""
    cfg = Arc(edges=TINY, rtol=1e-10)
    geo, lin = linearise(cfg, dict(currents=(200.0,)))
    s, _ = advance(cfg, geo, initial(geo), 20)

    def speed(p):  # through the potential and the pressure solves
        c, g = with_par(cfg, geo, lin, p)
        return step(c, g, s, fields(c, g, s.T, s.phi))[1]["u_max"]
    vjp = jax.jit(jax.vjp(speed, lin[0])[1])
    jvp = jax.jit(lambda t: jax.jvp(speed, (lin[0],), (t,))[1])
    ref = float(vjp(jnp.asarray(1.0))[0]["currents"][0])
    for k in (1e-20, 1e-12, 1.0, 1e12, 1e20):
        back, forward = float(vjp(jnp.asarray(k))[0]["currents"][0]) / k, float(jvp({"currents": jnp.array([k])})) / k
        assert (back, forward) == pytest.approx((ref, ref), rel=1e-7), (k, back, forward, ref)


def test_reverse_derivatives_of_the_monitors_are_finite_with_cells_at_rest():
    """The rods never move, and the square root in the Mach number has no derivative at zero speed."""
    cfg = Arc(edges=TINY, rtol=1e-12, pcg_steps=4000)
    geo, lin = linearise(cfg, dict(currents=(200.0,)))
    s, _ = advance(cfg, geo, initial(geo), 20)

    def monitor(p, key):
        c, g = with_par(cfg, geo, lin, p)
        return step(c, g, s, fields(c, g, s.T, s.phi))[1][key]
    for key in ("mach", "u_max", "t_max"):
        back = float(jax.grad(monitor)(lin[0], key)["currents"][0])
        forward = float(jax.jvp(lambda p: monitor(p, key), (lin[0],), ({"currents": jnp.ones(1)},))[1])
        print(key, back, forward)
        assert np.isfinite(back) and abs(back - forward) <= 1e-8 * abs(forward), (key, back, forward)


@pytest.mark.parametrize("names", [("cathode_work_function",), pytest.param(("currents", "cathode_cooling", "bare"), marks=pytest.mark.slow)])
def test_tangents_through_the_near_cathode_layer_match_finite_differences(names):
    cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), cathode="thermionic", sheath=True, tip_radius=1e-3, rtol=1e-13, pcg_steps=4000,
              cathode_work_function=2.6, richardson=5e4, emit_above=3323.0, bare=(4.2, 6.0e5))
    par = {k: v for k, v in dict(currents=(200.0,), cathode_work_function=2.6, cathode_cooling=4.5, bare=(4.2, 6.0e5)).items() if k in names}  # the activated table; in the slow set the current, the split of the face power and the bare table
    geo, lin = linearise(cfg, par)
    gas, z = geo["gasmask"] > 0, jnp.asarray(geo["z"])[None, None, :]
    T = jnp.where(gas, 12000.0, jnp.where(z < cfg.tips[0][2] + 2e-3, 3300.0, 2000.0))  # inside the switch between activated and bare tungsten
    phi = jnp.zeros(cfg.shape)
    for _ in range(12):
        phi = fields(cfg, geo, T, phi)["phi_next"]

    def outputs(c, g):  # one more field update from the converged potential, and the heat it gives the rod and the gas
        from meltax.arc import _volume, cathode_surface, energy_terms, widths
        em = fields(c, g, T, phi)
        F = tuple(jnp.zeros(cfg.shape[:ax] + (cfg.shape[ax] + 1,) + cfg.shape[ax + 1:]) for ax in range(3))
        terms = energy_terms(c, g, T, F, em, g["gas"](T))
        return dict(volts=em["volts"], rod=jnp.sum(cathode_surface(c, g, T, em["Jf"], em["layer"])[0] * _volume(widths(cfg))), gas=jnp.sum(terms["electron"] * _volume(widths(cfg))))
    p0 = lin[0]
    for k in par:
        for i in range(np.size(par[k])):
            e = np.zeros(np.shape(par[k]))
            e.flat[i] = 1.0
            tangent = {q: jnp.zeros_like(v) for q, v in p0.items()} | {k: jnp.asarray(e)}
            _, d = jax.jvp(lambda p: outputs(*with_par(cfg, geo, lin, p)), (p0,), (tangent,))
            fd = _fd(cfg, k, 1e-4 * abs(np.ravel(par[k])[i]), lambda c: outputs(c, setup(c)), i)
            print(k, i, {q: (float(d[q]), float(fd[q])) for q in d})
            for q in d:  # the layer tables are linearised in the parameter and interpolated, so agreement is to the table's curvature
                assert abs(float(d[q]) - float(fd[q])) <= 2e-3 * max(abs(float(fd[q])), 1e-6 * abs(float(outputs(cfg, geo)[q]))), (k, i, q, float(d[q]), float(fd[q]))


def test_reverse_mode_through_a_march_with_the_near_cathode_layer_matches_forward_mode_and_finite_differences():
    """The layer is evaluated on every interior face; where its current does not rise with the voltage (all but the tungsten faces) reverse mode gave nan."""
    cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), tips=((0.0, 0.0, 5e-3),), currents=(100.0,), cathode="thermionic", sheath=True, tip_radius=1e-3, t_rod=2500.0,
              em_every=2, rtol=1e-12, pcg_steps=4000)
    geo, lin = linearise(cfg, dict(currents=(100.0,)))
    s = advance(cfg, geo, initial(geo), 20)[0]
    mean = lambda c, g, s: jnp.sum(s.T * g["gasmask"]) / jnp.sum(g["gasmask"])
    reverse = float(window_gradient(cfg, geo, lin, s, mean, lin[0], 2)[1]["currents"][0])

    def window(p):
        c, g = with_par(cfg, geo, lin, p)
        return mean(c, g, block(c, g, block(c, g, s)))
    forward = float(jax.jit(lambda t: jax.jvp(window, (lin[0],), (t,))[1])({"currents": jnp.ones(1)}))
    fd = float(_fd(cfg, "currents", 1e-3, lambda c: dict(m=mean(c, geo, advance(c, setup(c), s, 2)[0])))["m"])
    print(reverse, forward, fd)
    assert abs(forward) > 1e-3 and reverse == pytest.approx(forward, rel=1e-8) and reverse == pytest.approx(fd, rel=1e-4)


def test_emission_cooling_can_be_differentiated_under_jit():
    cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), cathode="thermionic", tip_radius=1e-3, emission_cooling=4.52, em_every=2, rtol=1e-12, pcg_steps=4000)
    geo, lin = linearise(cfg, dict(emission_cooling=4.52))
    s = advance(cfg, geo, initial(geo), 2)[0]
    rod = lambda c, g, s: jnp.sum(s.T * (1 - g["gasmask"]))
    grad = float(window_gradient(cfg, geo, lin, s, rod, lin[0], 1)[1]["emission_cooling"])
    fd = float(_fd(cfg, "emission_cooling", 1e-3, lambda c: dict(m=rod(c, geo, advance(c, geo, s, 1)[0])))["m"])
    print(grad, fd)
    assert abs(fd) > 1e-3 and grad == pytest.approx(fd, rel=1e-5)


def test_window_gradient_with_a_thermionic_cathode_and_its_rod_matches_finite_differences():
    cfg = Arc(edges=uniform((16, 16, 12), (0.016, 0.016, 0.012)), cathode="thermionic", tip_radius=1e-3, rod_length=0.03, em_every=2, rtol=1e-12, pcg_steps=4000)
    geo, lin = linearise(cfg, dict(currents=cfg.currents))
    s = advance(cfg, geo, initial(geo), 2)[0]
    means = lambda g, s: jnp.stack([jnp.sum(s.T * g["gasmask"]) / jnp.sum(g["gasmask"]), jnp.sum(s.T * g["held"]) / jnp.sum(g["held"])])  # gas, and the rod's held end
    # steps of 0.005 and 0.00125 A give the same difference to 1e-9 (1.654369092 K/A for the gas); over 0.02 A the
    # mean is not smooth and the difference is 1.6562
    fd = _fd(cfg, "currents", 0.005, lambda c: {"m": means(setup(c), advance(c, setup(c), s, 2)[0])})["m"]
    assert float(fd[0]) > 0.1 and float(fd[1]) > 0.1
    # One reverse pass for both, each mean over its own finite difference: reverse mode through the conduction across the
    # rod's surface and through the rod beyond the domain. An error of 1e-4 in either part moves the sum from 2 by as much.
    value, grad = window_gradient(cfg, geo, lin, s, lambda c, g, s: jnp.sum(means(g, s) / fd), {"currents": jnp.asarray(cfg.currents)}, 2)
    assert float(grad["currents"][0]) == pytest.approx(2.0, rel=5e-5), float(value)


@pytest.mark.slow
def test_steady_sensitivities_by_the_adjoint_match_re_converged_finite_differences():
    cfg = Arc(edges=TINY, currents=(100.0,), rtol=1e-10, em_every=10)  # 200 A on this grid does not settle
    par = dict(currents=(100.0,), radiation_scale=1.0, t_anode=1000.0)
    geo, lin = linearise(cfg, par)
    s, _ = advance(cfg, geo, initial(geo), 5000)
    volts = lambda c, g, s: fields(c, g, s.T, s.phi)["volts"]
    t_max = lambda c, g, s: jnp.max(g["gasmask"] * s.T)
    dv, it_v = sensitivity(cfg, geo, lin, s, volts, lin[0], restart=400)
    dt, it_t = sensitivity(cfg, geo, lin, s, t_max, lin[0], restart=400)
    assert max(it_v, it_t) < 800  # block vjps; the march took 5000 blocks

    def steady(c):
        g = setup(c)
        s1, _ = advance(c, g, s, 2500)
        return dict(volts=volts(c, g, s1), t_max=t_max(c, g, s1))
    for k, h, q, adj in (("currents", 1.0, "volts", dv), ("radiation_scale", 0.01, "volts", dv), ("t_anode", 50.0, "t_max", dt)):
        fd = _fd(cfg, k, h, steady)[q]
        assert float(np.ravel(adj[k])[0]) == pytest.approx(float(fd), rel=0.03), (k, q)


@pytest.mark.parametrize("limits", [dict(max_iter=20, restart=20), dict(method="fixed", max_iter=5)])
def test_an_unconverged_adjoint_raises(limits):
    """GMRES reports the failure itself; the fixed point is judged by its residual."""
    cfg = Arc(edges=TINY, currents=(100.0,), rtol=1e-10, em_every=10)
    geo, lin = linearise(cfg, dict(currents=(100.0,)))
    s, _ = advance(cfg, geo, initial(geo), 200)
    with pytest.raises(RuntimeError, match="relative residual.*max_iter"):
        sensitivity(cfg, geo, lin, s, lambda c, g, s: fields(c, g, s.T, s.phi)["volts"], lin[0], **limits)


def test_the_adjoint_solve_judges_the_vector_it_returns():
    """A small step of the fixed point can hide a large residual: here the third entry appears two iterations later."""
    b, gt = np.array([1.0, 0.0, 0.0]), lambda v: np.array([0.0, 1e-7 * v[0], 1e7 * v[1]])
    with pytest.raises(RuntimeError, match=r"relative residual of 7.1e-01.* after 2 block vjps"):
        _solve_adjoint(gt, b, 1e-6, 1, "fixed", 20)
    lam, vjps = _solve_adjoint(gt, b, 1e-6, 10, "fixed", 20)
    np.testing.assert_allclose(lam, [1.0, 1e-7, 1.0], rtol=1e-12)
    assert vjps == 4


@pytest.mark.parametrize("size", [1e-310, 1e-200, 1e-150, 1.0, 1e150, 1e200])
def test_the_adjoint_solve_does_not_depend_on_the_size_of_the_right_hand_side(size):
    half, b = lambda v: 0.5 * v, np.array([size, 0.0])
    with pytest.raises(RuntimeError, match="relative residual of 1.4e-01"):  # 1/7
        _solve_adjoint(half, b, 1e-6, 1, "fixed", 20)
    for method in ("gmres", "fixed"):
        lam, vjps = _solve_adjoint(half, b, 1e-6, 100, method, 20)
        assert vjps > 0 and lam[0] / size == pytest.approx(2.0, rel=2e-6) and lam[1] == 0, method


@pytest.mark.parametrize("method", ["gmres", "fixed"])
def test_the_adjoint_solve_with_a_zero_right_hand_side_and_with_nan(method):
    lam, _ = _solve_adjoint(lambda v: 0.5 * v, np.zeros(3), 1e-6, 10, method, 20)
    assert np.all(lam == 0)
    with pytest.raises(RuntimeError, match="not finite"):
        _solve_adjoint(lambda v: np.nan * v, np.ones(3), 1e-6, 10, method, 20)
    with pytest.raises(RuntimeError, match="right-hand side.*not finite"):
        _solve_adjoint(lambda v: 0.5 * v, np.array([1.0, np.inf]), 1e-6, 10, method, 20)


@pytest.mark.parametrize("method", ["gmres", "fixed"])
def test_the_adjoint_solve_at_the_largest_number(method):
    largest = np.array([np.finfo(float).max])
    assert _solve_adjoint(lambda v: 0.0 * v, largest, 1e-6, 100, method, 20)[0] == largest
    with pytest.raises(RuntimeError, match="too large"):  # 2e308
        _solve_adjoint(lambda v: 0.5 * v, np.array([1e308]), 1e-6, 100, method, 20)


def test_window_gradient_of_a_time_accurate_two_cathode_segment_matches_finite_differences():
    tips, axes = ring(n=2, radius=4e-3, gap=8e-3, tilt=20.0, phase=0.0)
    cfg = Arc(edges=TINY, tips=tips, axes=axes, currents=(100.0, 80.0), rtol=1e-12, pcg_steps=4000, em_every=5)
    s, _ = advance(cfg, setup(cfg), initial(setup(cfg)), 20)  # pseudo-time: a cold start is too violent time-accurately
    cfg = replace(cfg, local_time=False)
    # unequal currents: with mirror-symmetric arcs the time step, a minimum over cells, has a kink in the currents
    par = dict(currents=(100.0, 80.0), radiation_scale=1.0)
    geo, lin = linearise(cfg, par)
    objective = lambda c, g, s: fields(c, g, s.T, s.phi)["volts"] + 1e-9 * jnp.sum(g["gasmask"] * s.T**2)
    value, grad = window_gradient(cfg, geo, lin, s, objective, lin[0], 4)

    def window(c):
        g = setup(c)
        return dict(J=objective(c, g, advance(c, g, s, 4)[0]))
    assert float(value) == pytest.approx(float(window(cfg)["J"]), rel=1e-10)
    for k in par:
        for i, v in enumerate(np.ravel(par[k])):
            # relative steps of 1e-3, 1e-4, 1e-5 and 1e-6 leave the difference 5e-5, 1e-5, 2e-6 and 1e-7 from the gradient
            fd = float(_fd(cfg, k, 1e-6 * v, window, i)["J"])
            assert float(np.ravel(grad[k])[i]) == pytest.approx(fd, rel=1e-5), (k, i, float(np.ravel(grad[k])[i]), fd)


@pytest.mark.parametrize("cathode", ["plane", "thermionic"])
def test_single_precision_preconditioner_changes_neither_the_arc_nor_its_derivatives(cathode):
    """Only the preconditioner is applied in single precision: the same solution within the error the solver tolerance
    leaves in either after 20 updates (up to 30 rtol against a converged run), at most 40 % more iterations, and derivatives
    right for seeds of 1e-40, 1 and 1e40."""
    runs = []
    for single in (False, True):
        cfg = Arc(edges=TINY, single_preconditioner=single, **(dict(cathode=cathode, tip_radius=1e-3) if cathode == "thermionic" else {}))
        geo, lin = linearise(cfg, dict(currents=(200.0,)))
        s, mon = advance(cfg, geo, initial(geo), 20)

        def speed(p):  # through the potential and the pressure solves
            c, g = with_par(cfg, geo, lin, p)
            return step(c, g, s, fields(c, g, s.T, s.phi))[1]["u_max"]
        assert ("f32" in str(jax.make_jaxpr(lambda T: fields(cfg, geo, T, s.phi)["phi"])(s.T))) == single  # the option is connected
        vjp = jax.jit(jax.vjp(speed, lin[0])[1])
        runs.append((s, {k: float(v) for k, v in mon.items()}, [float(vjp(jnp.asarray(k))[0]["currents"][0]) / k for k in (1.0, 1e-40, 1e40)]))
    (s0, m0, d0), (s1, m1, d1) = runs
    print({k: (m0[k], m1[k]) for k in ("volts", "energy", "pcg_phi", "pcg_p")}, d0, d1)
    assert float(jnp.max(jnp.abs(s1.phi - s0.phi))) <= 100 * cfg.rtol * float(jnp.max(jnp.abs(s0.phi)))
    assert abs(m1["volts"] - m0["volts"]) <= 10 * cfg.rtol * m0["volts"] and abs(m1["energy"] - m0["energy"]) <= 10 * cfg.rtol
    assert all(m1[k] <= 1.4 * m0[k] + 2 for k in ("pcg_phi", "pcg_p"))
    assert d0 + d1 == pytest.approx([d0[0]] * 6, rel=1e-4)


def test_single_precision_preconditioner_leaves_the_derivatives_as_in_double():
    """A thermionic arc five updates from the start, coarse: with derivative solves in single its gradient was off by up to 1e-3."""
    cfg = Arc(edges=arc_grid(6e-4, 0.012, 3e-3, 3e-3, 5e-3, 7e-4), currents=(200.0,), tips=((0.0, 0.0, 5e-3),), t_anode=1000.0,
              cathode="thermionic", tip_radius=7e-4, single_preconditioner=False, rtol=1e-8)  # each side below is only as exact as its own solves
    geo = setup(cfg)
    s, _ = advance(cfg, geo, initial(geo), 5)
    one = replace(cfg, single_preconditioner=True)

    def sum_B2(c):
        return lambda T: jnp.sum(fields(c, geo, T, s.phi)["B"] ** 2)

    def along_T(c):  # compiled: eager, the error is far smaller
        return float(jnp.vdot(jax.jit(jax.grad(sum_B2(c)))(s.T) * geo["gasmask"], s.T))
    assert along_T(one) == pytest.approx(along_T(cfg), rel=3e-8)
    assert "f32" in str(jax.make_jaxpr(sum_B2(one))(s.T))  # the solve itself is in single and shows: the next check is not empty
    forward, reverse = jax.linearize(sum_B2(one), s.T)[1], jax.vjp(sum_B2(one), s.T)[1]
    for jaxpr in (jax.make_jaxpr(forward)(s.T), jax.make_jaxpr(reverse)(jnp.ones(()))):
        assert "f32" not in str(jaxpr)  # nor does forward mode solve in single


def test_a_solve_that_hits_its_cap_early_in_a_record_is_reported_after_later_solves_converge():
    cfg = Arc(edges=TINY, em_every=2)
    geo = setup(cfg)
    s, _ = advance(cfg, geo, initial(geo), 60)
    s = s._replace(phi=-300.0 * s.phi)  # a start so far off that the first potential solve is much harder than the later ones
    free = advance(cfg, geo, s, 6)[1]
    hard, last = int(free["pcg_phi_peak"]), int(free["pcg_phi"])
    assert hard >= last + 8
    cap = (hard + last) // 2
    record = solve(replace(cfg, pcg_steps=cap), steps=6, chunk=6, state=s, log=None)[2][0]
    print(hard, last, cap, record["pcg_phi"], record["pcg_phi_peak"])
    assert record["pcg_phi"] < cap == record["pcg_phi_peak"] and record["solver_capped"] == 1.0


def test_reverse_mode_of_a_field_update_keeps_a_state_per_flow_step_not_the_inside_of_the_step():
    def scratch(em_every):  # bytes of the compiled gradient's temporaries
        cfg = Arc(edges=TINY, em_every=em_every)
        geo = setup(cfg)
        s = initial(geo)
        grad = jax.jit(jax.grad(lambda T: jnp.sum(block(cfg, geo, s._replace(T=T)).T)))
        return grad.lower(s.T).compile().memory_analysis().temp_size_in_bytes
    per_step = (scratch(9) - scratch(1)) / 8 / (16 * 16 * 14)
    assert per_step < 500, per_step  # a state is 9 doubles a cell; the step's internals are thousands of bytes a cell


@pytest.mark.parametrize("single_preconditioner", [False, True])
def test_elliptic_transpose_max_iterations_returns_nan_grad(single_preconditioner):
    """When primal converges (exact x0) but transpose hits MAX_ITERATIONS, jax.grad returns NaN instead of a finite unconverged cotangent."""
    from solvax.pcg import CONVERGED
    from meltax.arc import _elliptic, _volume, widths

    cfg = Arc(edges=TINY, rtol=1e-12, pcg_steps=1, single_preconditioner=single_preconditioner)
    geo = setup(cfg)
    vol = _volume(widths(cfg))
    rng = np.random.default_rng(0)
    coeff = jnp.asarray(1.0 + 5.0 * rng.random(cfg.shape))
    x_true = jnp.asarray(rng.standard_normal(cfg.shape))
    rhs = geo["op_phi"].with_coefficients(conductivity=coeff).apply(x_true)
    cot = jnp.asarray(rng.standard_normal(cfg.shape))

    _, x, it, status = _elliptic(geo["op_phi"], geo["fd_phi"], coeff, rhs, x_true, cfg, vol, True)
    assert int(status) == int(CONVERGED)
    assert int(it) == 0
    assert bool(jnp.all(jnp.isfinite(x)))

    def loss(b):
        _, sol, _, _ = _elliptic(geo["op_phi"], geo["fd_phi"], coeff, b, x_true, cfg, vol, True)
        return jnp.sum(sol * cot)

    g = jax.grad(loss)(rhs)
    assert bool(jnp.all(jnp.isnan(g)))


@pytest.mark.parametrize("scale", [1e-9, 1e-12])
def test_elliptic_jvp_tiny_tangent_ignores_nonzero_warm_start(scale):
    """JVP solves from x0=None, so a nonzero primal warm start does not corrupt a scaled tiny tangent."""
    from solvax.pcg import CONVERGED
    from meltax.arc import _elliptic, _volume, widths

    cfg = Arc(edges=TINY, rtol=1e-12, pcg_steps=1000)
    geo = setup(cfg)
    vol = _volume(widths(cfg))
    rng = np.random.default_rng(1)
    coeff = jnp.asarray(1.0 + 0.5 * rng.random(cfg.shape))
    rhs = jnp.asarray(rng.standard_normal(cfg.shape))
    d_rhs = scale * jnp.asarray(rng.standard_normal(cfg.shape))
    x0 = jnp.full(cfg.shape, 1e-4)

    def solve_rhs(b, init):
        _, x, _, status = _elliptic(geo["op_phi"], geo["fd_phi"], coeff, b, init, cfg, vol, True)
        return x, status

    (x_warm, status_warm), (dx_warm, _) = jax.jvp(lambda b: solve_rhs(b, x0), (rhs,), (d_rhs,))
    (x_zero, status_zero), (dx_zero, _) = jax.jvp(lambda b: solve_rhs(b, jnp.zeros_like(x0)), (rhs,), (d_rhs,))
    assert int(status_warm) == int(CONVERGED) and int(status_zero) == int(CONVERGED)
    assert float(jnp.linalg.norm(dx_warm - dx_zero)) == 0.0

    # Verify adjoint parity <vjp(cot), d_rhs> == <cot, jvp(d_rhs)> for symmetric A
    cot = jnp.asarray(rng.standard_normal(cfg.shape))
    _, vjp_fn = jax.vjp(lambda b: solve_rhs(b, x0)[0], rhs)
    g_cot = vjp_fn(cot)[0]
    lhs = float(jnp.sum(g_cot * d_rhs))
    rhs_ip = float(jnp.sum(cot * dx_warm))
    assert abs(lhs - rhs_ip) <= 1e-11 * abs(rhs_ip), (lhs, rhs_ip)


def test_elliptic_pcg_breakdown_status_propagates_and_guards_solution():
    """NONFINITE breakdown status propagates and guards x to NaN instead of silently returning x0."""
    from solvax.pcg import CONVERGED, NONFINITE
    from meltax.arc import _elliptic, _volume, widths

    cfg = Arc(edges=TINY, rtol=1e-10, pcg_steps=100)
    geo = setup(cfg)
    vol = _volume(widths(cfg))
    coeff = jnp.ones(cfg.shape)
    rhs = jnp.full(cfg.shape, jnp.nan)
    x0 = jnp.full(cfg.shape, 7.0)

    _, x, _, status = _elliptic(geo["op_phi"], geo["fd_phi"], coeff, rhs, x0, cfg, vol, True)
    assert int(status) == int(NONFINITE) and int(status) != int(CONVERGED)
    assert bool(jnp.all(jnp.isnan(x)))
