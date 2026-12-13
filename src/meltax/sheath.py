"""Near-cathode non-equilibrium layer of an atmospheric-pressure argon arc on a thermionic cathode, in SI units.

The layer is a collisionless space-charge sheath next to the surface and a quasi-neutral ionization layer between the
sheath and the arc plasma, in the compact form of Benilov, Cunha and Naidis, Plasma Sources Sci. Technol. 14, 517
(2005), Appendix A (BCN), which builds on Benilov and Marotta, J. Phys. D 28, 1869 (1995) (BM) and Benilov and Cunha,
J. Phys. D 35, 1736 (2002) (BC). For a wall temperature Tw and a near-cathode voltage drop U, with Th = Tw:

    J_i = n_is v_s, v_s = (k(Th + Te)/m_i)^1/2                                        BCN (6)
    J_e = n_is/4 (8kTe/(pi m_e))^1/2 exp(-e U_D/kTe)                                  BCN (7)
    J_em = A_R Tw^2 exp(-(A_em - dA)/kTw)/e, dA = (e^3 E_w/(4 pi eps0))^1/2         Richardson-Schottky
    E_w^2 = (2 n_is kTh/eps0)[(v+^3 - v-^3)/(6 u_i^3) - 4/3 - 2b + b exp(-e U_D/kTe)]    BCN (8), (9), b = Te/Th
    n_is/n_inf = a C2 (1+b)^1/2/(C2 + 2 a C2 (1+b)^1/2 + a^2 (1+b)^1/2)                    BCN (11)
    U_i = (kTe/e) ln(n_inf/n_is), U = U_D + U_i                                         BCN (13)
    J_em(2kTw + eU_D - dA) + (e(J_em - J_e) + j) U_i/2
        = J_e(2kTe + eU_D - dA) + 3.2 j kTe/e + J_i E                                      BCN (14)
    j = e(J_i + J_em - J_e)                                                             BCN (10)
    q = J_i(eU_D + E - A) + e J_i U_i/2 + J_e(2kTe + A - dA) - J_em(2kTw + A - dA)         BC (4)-(8)

n_inf is the singly charged ion density from the two-temperature Saha equation at Te with Dalton's law at Th (BCN
section 2; no Debye lowering, no multiply charged ions, as in BC). C2(b, n_inf/n_a,inf) is Benilov, J. Phys. D 28, 286
(1995), Eq. (37). a = (2 C_ia Q_ia/(3 k_i))^1/2 (Benilov and Naidis, Phys. Rev. E 57, 2230 (1998) (BN), Eq. (56)), with
C_ia = (16 kTh/(pi m_i))^1/2, Q_ia = 2(a_x - b_x ln(2kTh/1 eV))^2 (BN (64), resonant charge exchange after Devoto) and k_i = k_dir + k_step from BN (57)-(59), (61),
(63) with the argon constants of BN Table I. Adding (14) to q gives the energy balance of the whole layer,
j U = q + (j/e)(A + 3.2 kTe) (BCN (10)), which therefore holds to the accuracy of the root of (14). q excludes the
radiation of the surface. A is the cooling work function: it equals A_em unless ``cooling_work_function`` is given.

The two unknowns reduce to one: U_i depends on Te alone, so U_D = U - U_i and (14) is a scalar equation for Te. Its
lowest root is taken, as in Benilov, J. Phys. D 41, 144001 (2008), section 3.2.1; it is bracketed on a fixed log-Te grid
from 0.1 to 40 eV, bisected a fixed number of times and finished with one Newton step that carries the derivative
(implicit function theorem). Where the root has U_D < 0 (U below the ionization-layer drop, about 4-6 V), or no root
lies in the bracket, the model has no solution; there the result is blended with weight 0.5(1 + tanh(U_D/0.1 V)), key ``plasma``, into bare Richardson
emission without Schottky lowering, j = A_R Tw^2 exp(-A_em/kTw), q = -(j/e)(A + 2kTw), Te = Tw, U_D = 0. The blend is a
numerical device, not physics: closure holds where ``plasma`` is 1 to round-off, i.e. U_D above about 1.5 V.

``cooling_work_function`` reproduces the device of Sansonnens, Haidar and Lowke, J. Phys. D 33, 148 (2000) for
thoriated tungsten (emission with 2.6 eV and A_R = 5e4 A m^-2 K^-2, cooling with 4.5 eV). It is not rigorous: an
emitted electron takes from the lattice the work function of the patch it leaves, so a homogeneous surface cannot emit
with one value and cool with another. The layer equations themselves only see A_em; the cooling value enters q alone.

``form="2002"`` drops dA from both sides of (14) and uses A - dA in q (BC (9), (10)), the variant behind the figures of
BC; then j U = q + (j/e)(A - dA + 3.2 kTe). ``heavy_temperature`` replaces Th = Tw (BC used 4000 K).
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax.scipy.special import gammainc

jax.config.update("jax_enable_x64", True)

KB, QE, ME, EPS0, HP = 1.380649e-23, 1.602176634e-19, 9.1093837015e-31, 8.8541878128e-12, 6.62607015e-34
MI, EV, RY = 39.948 * 1.66053906660e-27, 1.602176634e-19 / 1.380649e-23, 13.6
# BN Table I, argon: ionization energy and first excited level below the limit (eV), ground-state statistical weights
# of ion and atom, threshold slope of the ionization cross-section (m^2/eV), charge-exchange fit Q^1/2 = a - b ln(eps/eV).
I_AR, E1_AR, G_ION, G_ATOM, C_I, A_QX, B_QX = 15.75, 4.11, 6.0, 1.0, 18e-22, 7.0e-10, 0.60e-10
FIELDS, LOGS = ("j", "q", "te", "ud", "ions", "emission", "back", "plasma"), ("j", "ions", "emission", "back")
GRID = jnp.linspace(jnp.log(0.1 * EV), jnp.log(40.0 * EV), 48)


def saha(te, th, p):
    """Ion and atom densities, m^-3: n^2/n_a = 2 (g_i/g_a)(2 pi m_e kTe/h^2)^3/2 exp(-I/kTe), p = (n + n_a)kTh + n kTe."""
    s = 2 * G_ION / G_ATOM * (2 * jnp.pi * ME * KB * te / HP**2) ** 1.5 * jnp.exp(-I_AR * EV / te)
    b, c = s * (1 + te / th), 4 * s * p / (KB * th)
    n = 2 * s * p / (KB * th) / (b + jnp.sqrt(b * b + c))
    return n, jnp.maximum((p - n * KB * (th + te)) / (KB * th), 1e-12 * n)


def ionization_rate(te):
    """k_i(Te), m^3/s: direct (BN (58)) plus stepwise in the modified diffusion approximation (BN (59), (61), (63))."""
    x, de = te / EV, I_AR - E1_AR
    kdir = C_I * jnp.sqrt(8 * KB * te / (jnp.pi * ME)) * (I_AR + 2 * x) * jnp.exp(-I_AR / x)
    k1 = 4.3e-14 * (x / RY) ** 0.7 * (de / RY) ** -2.2 * jnp.exp(-de / x)
    k2 = 1.3e-14 * G_ION / G_ATOM * (RY / x) ** 3 * jnp.exp(-I_AR / x)
    return kdir + 1 / (1 / k1 + gammainc(2.5, E1_AR / x) / k2)  # 4/(3 sqrt(pi)) gamma(5/2, x) is the regularized P


def c2(beta, gamma):
    """Benilov 1995 Eq. (37), A = gamma(1 + beta), B = beta gamma; its Taylor series in B below B = 0.02."""
    B, c = beta * gamma, 1 / (1 + gamma)
    small = B < 0.02
    Bs = jnp.where(small, 1.0, B)
    A = gamma + Bs
    exact = (-(3 * A + 4) / (3 * Bs) + (A + 1) * (2 * A + 1) / Bs**2 + 2 * (A + 1) ** 2 / Bs**3
             - 2 * (A + 1) ** 2 * (Bs + 1) / (c * Bs**4) * jnp.log1p(Bs * c))
    series = 1 / 3 + c / 6 + B * (c / 6 - c**2 / 15) + B**2 * (c**3 / 30 - c**2 / 15) + B**3 * (c**3 / 30 - 2 * c**4 / 105)
    return jnp.sqrt(jnp.where(small, series, exact))


def ionization_layer(te, th, p):
    """n_inf (m^-3), n_is/n_inf (BCN (11)), U_i (V), a (BN (56)) and the ionization degree n_inf/(n_inf + n_a)."""
    n, na = saha(te, th, p)
    beta, r = te / th, jnp.sqrt(1 + te / th)
    q = 2 * (A_QX - B_QX * jnp.log(2 * th / EV)) ** 2
    a = jnp.sqrt(2 * jnp.sqrt(16 * KB * th / (jnp.pi * MI)) * q / (3 * ionization_rate(te)))
    k = c2(beta, n / na)
    f = a * k * r / (k + 2 * a * k * r + a * a * r)
    return n, f, -te / EV * jnp.log(f), a, n / (n + na)


def _state(te, tw, u, th, p, wf, ar, wc, s2005):
    n, f, ui, a, omega = ionization_layer(te, th, p)
    ud = u - ui
    udp, nis, b = jnp.maximum(ud, 0.0), n * f, te / th
    vs, w = jnp.sqrt(KB * (th + te) / MI), jnp.sqrt(KB * th / MI)
    ji = nis * vs
    je = 0.25 * nis * jnp.sqrt(8 * KB * te / (jnp.pi * ME)) * jnp.exp(-udp * EV / te)
    vp, vm = (jnp.sqrt((vs + sg * w) ** 2 + 2 * QE * udp / MI) for sg in (1, -1))
    br = 2 * vs * (vp * vp + vp * vm + vm * vm) / (3 * w * w * (vp + vm)) - 4 / 3 - 2 * b + b * jnp.exp(-udp * EV / te)
    da = jnp.sqrt(QE * jnp.sqrt(2 * nis * KB * th / EPS0 * jnp.maximum(br, 1e-30)) / (4 * jnp.pi * EPS0))  # V
    jem = ar * tw**2 * jnp.exp(-(wf - da) * EV / tw) / QE
    j = QE * (ji + jem - je)
    s = da * s2005
    res = QE * (jem * (2 * tw / EV + udp - s) + (jem - je + j / QE) * ui / 2 - je * (2 * te / EV + udp - s) - 3.2 * j / QE * te / EV - ji * I_AR)
    q = QE * (ji * (udp + I_AR - wc + da - s) + ji * ui / 2 + je * (2 * te / EV + wc - da) - jem * (2 * tw / EV + wc - da))
    return dict(res=res, j=j, q=q, te=te, ud=ud, ions=QE * ji, emission=QE * jem, back=QE * je, schottky=da, alpha=a, omega=omega)


@partial(jax.jit, static_argnames=("form", "n_bisect"))
def layer(tw, u, work_function=4.5, richardson=6.0e5, cooling_work_function=None, pressure=101325.0, heavy_temperature=None, form="2005", n_bisect=44):
    """Layer state for wall temperature tw (K) and near-cathode voltage u (V), broadcast elementwise: j (A/m^2, from the
    plasma into the cathode), q (W/m^2, plasma to surface, radiation excluded), te (K), ud (V), and the current densities
    ions, emission and back (A/m^2), the Schottky lowering schottky (V) and plasma (1 where the layer solution exists, see the module docstring)."""
    wc = work_function if cooling_work_function is None else cooling_work_function
    tw, u = jnp.broadcast_arrays(jnp.asarray(tw, float), jnp.asarray(u, float))
    th = tw if heavy_temperature is None else jnp.broadcast_to(jnp.asarray(heavy_temperature, float), tw.shape)
    st = lambda lt, a: _state(jnp.exp(lt), *a, pressure, work_function, richardson, wc, float(form == "2005"))
    sa = [jax.lax.stop_gradient(x) for x in (tw, u, th)]
    r = st(GRID, [x[..., None] for x in sa])["res"]
    i = jnp.clip(jnp.argmax(r < 0, -1), 1, GRID.size - 1)
    ok = jnp.any(r < 0, -1) & (r[..., 0] > 0)

    def bisect(_, b):
        m = 0.5 * (b[0] + b[1])
        pos = st(m, sa)["res"] > 0
        return jnp.where(pos, m, b[0]), jnp.where(pos, b[1], m)
    lo, hi = jax.lax.fori_loop(0, n_bisect, bisect, (GRID[i - 1], GRID[i]))
    lt = jax.lax.stop_gradient(0.5 * (lo + hi))
    f, df = jax.jvp(lambda x: st(x, [tw, u, th])["res"], (lt,), (jnp.ones_like(lt),))
    step = f / jnp.where(df == 0, 1.0, df)
    lt = lt - jnp.where(jnp.abs(step) < hi - lo + 1e-9, step, 0.0)
    out = st(lt, [tw, u, th])
    w = jnp.where(ok, 0.5 * (1 + jnp.tanh(out["ud"] / 0.1)), 0.0)
    bare = richardson * tw**2 * jnp.exp(-work_function * EV / tw)
    fall = dict(j=bare, q=-bare * (wc + 2 * tw / EV), te=tw, ud=0.0 * tw, ions=0.0 * tw, emission=bare, back=0.0 * tw, schottky=0.0 * tw)
    res = {k: w * jnp.where(ok, out[k], 0.0) + (1 - w) * fall[k] for k in fall}
    return dict(res, plasma=w)


def table(tw_grid, u_grid, **material):
    """layer() on the grid tw_grid x u_grid for interpolate(): j, ions, emission and back as logarithms, q as q/j (V),
    which is smooth where q itself grows like the emission (q/j = U - (A + 3.2 kTe)/e where the layer exists)."""
    tw, u = jnp.asarray(tw_grid, float), jnp.asarray(u_grid, float)
    out = layer(tw[:, None], u[None, :], **material)
    out["q"] = out["q"] / out["j"]
    return dict(tw=tw, u=u, **{k: jnp.log(jnp.maximum(out[k], 1e-300)) if k in LOGS else out[k] for k in FIELDS})


def interpolate(tab, tw, u):
    """Bilinear interpolation of a table() in (tw, u) of log j, q/j, Te, U_D and the logarithms of the current densities;
    clamped to the table. Continuous, with derivatives that jump across grid lines."""
    def axis(g, x):
        x = jnp.clip(x, g[0], g[-1])
        i = jnp.clip(jnp.searchsorted(g, x) - 1, 0, g.size - 2)
        return i, (x - g[i]) / (g[i + 1] - g[i])
    tw, u = jnp.broadcast_arrays(jnp.asarray(tw, float), jnp.asarray(u, float))
    (i, x), (k, y) = axis(tab["tw"], tw), axis(tab["u"], u)
    lin = lambda f: (1 - x) * ((1 - y) * f[i, k] + y * f[i, k + 1]) + x * ((1 - y) * f[i + 1, k] + y * f[i + 1, k + 1])
    out = {k2: jnp.exp(lin(tab[k2])) if k2 in LOGS else lin(tab[k2]) for k2 in FIELDS}
    return dict(out, q=out["q"] * out["j"])
