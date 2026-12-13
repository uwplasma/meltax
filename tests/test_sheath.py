"""Physics of the near-cathode layer (meltax.sheath) against its own energy balance, limits and published curves.

Published values marked "read off" were read from the figure by pixel position on a 300-400 dpi rendering of the
open-access PDF; the stated tolerances cover that reading error (about 1 % of the axis span on a linear axis, about
5 % of the value on a logarithmic one) plus small differences in rate data the papers do not tabulate.
"""
import jax
import numpy as np
import pytest

from meltax import sheath as S

W = dict(work_function=4.55, richardson=6.02e5)  # pure tungsten as in Benilov and Cunha 2002
THW = dict(work_function=2.6, richardson=5e4, cooling_work_function=4.5)  # Sansonnens, Haidar and Lowke 2000
BC = dict(W, heavy_temperature=4000.0, form="2002")  # the settings behind the figures of Benilov and Cunha 2002


def _peak_and_zero(u, tw, **kw):
    q = np.asarray(S.layer(tw, u, **kw)["q"])
    k = q.argmax()
    z = np.where((q[:-1] > 0) & (q[1:] <= 0))[0][0]
    zero = tw[z] - q[z] * (tw[z + 1] - tw[z]) / (q[z + 1] - q[z])
    return tw[k], q[k], zero


@pytest.mark.parametrize("mat", [W, THW])
def test_energy_balance_of_the_layer_closes(mat):
    """j U = q + (j/e)(A + 3.2 kTe), BCN Eq. (10), wherever the layer solution exists; A is the cooling work function."""
    tw, u = np.linspace(1500, 5000, 36)[:, None], np.linspace(3, 60, 39)[None, :]
    o = {k: np.asarray(v) for k, v in S.layer(tw, u, **mat).items()}
    A = mat.get("cooling_work_function", mat["work_function"])
    ok = o["plasma"] > 1 - 1e-12
    err = np.abs(o["j"] * u - o["q"] - o["j"] * (A + 3.2 * o["te"] / S.EV)) / (o["j"] * u)
    print("closure", err[ok].max(), "plasma fraction", ok.mean())
    assert ok.mean() > 0.85 and err[ok].max() < 1e-9
    assert all(np.isfinite(v).all() for v in o.values()) and (o["j"] > 0).all()


def test_low_wall_temperature_current_follows_richardson_schottky():
    """At Tw = 1500-2000 K the emission is bare Richardson up to a Schottky lowering below 0.02 eV, and the current is the
    emission times a factor set by the electron energy budget: with J_e negligible, BCN (14) gives
    J_i/J_em = (2kTw + eU - dA - 3.2kTe)/(E + 3.2kTe - eU_i/2), so j/J_em is nearly independent of Tw. It is close to 1
    only at low U (1.0-1.3 at 8 V, about 2.3 at 20 V)."""
    tw, u = np.array([1500.0, 1750.0, 2000.0])[:, None], np.array([8.0, 20.0, 60.0])[None, :]
    o = {k: np.asarray(v) for k, v in S.layer(tw, u, **W).items()}
    bare = W["richardson"] * tw**2 * np.exp(-W["work_function"] * S.EV / tw)
    assert np.all(o["plasma"] > 1 - 1e-12) and np.all(o["schottky"] < 0.02)
    assert np.allclose(o["emission"], bare * np.exp(o["schottky"] * S.EV / tw), rtol=1e-12)
    kte, ui = o["te"] / S.EV, u - o["ud"]
    ratio = (2 * tw / S.EV + u - o["schottky"] - 3.2 * kte) / (S.I_AR + 3.2 * kte - ui / 2)
    print("j/J_em", o["j"] / o["emission"])
    assert np.allclose((o["ions"] / o["emission"])[:, 1:], ratio[:, 1:], rtol=1e-6)
    assert np.all(np.ptp(o["j"] / o["emission"], 0)[1:] < 0.1 * (o["j"] / o["emission"])[0, 1:])
    assert np.all(np.abs(o["j"][:, 0] / o["emission"][:, 0] - 1) < 0.3)


def test_current_grows_with_wall_temperature_and_layer_is_physical():
    """dj/dTw > 0 at fixed U; in the range of the maximum of q (BM Fig. 3 and Table 1, BC Figs. 4 and 6) the ion fraction
    is 0.05-0.8 and Te is 1-5 eV, both increasing with U."""
    tw = np.linspace(2500, 5000, 101)
    fracs, tes = [], []
    for u in (8.0, 12.0, 20.0, 30.0):
        o = {k: np.asarray(v) for k, v in S.layer(tw, u, **W).items()}
        assert np.all(np.diff(o["j"]) > 0)
        k = o["q"].argmax()
        fracs.append(o["ions"][k] / o["j"][k])
        tes.append(o["te"][k] / S.EV)
    print("ion fraction at q max", fracs, "Te (eV)", tes)
    assert all(0.05 < f < 0.8 for f in fracs) and all(1.0 < t < 5.0 for t in tes)
    assert np.all(np.diff(tes) > 0)


def test_c2_limits_match_benilov_naidis_closed_forms():
    """Benilov 1995 Eq. (37) tends to C1(b) of BN Eq. (11) for a fully ionized edge and to ((2g+3)/(6g+6))^1/2 of BN
    Appendix A for b -> 0; C1 runs from 0.674 at b = 1 to 1 (BN text)."""
    b = np.array([1.0, 2.0, 5.0, 10.0])
    c1 = np.sqrt((1 + b) * (2 + b) / b**2 - 2 * (1 + b) ** 2 / b**3 * np.log1p(b))
    assert np.allclose(S.c2(b, 1e7), c1, rtol=1e-6) and abs(c1[0] - 0.674) < 1e-3
    g = np.array([1e-3, 0.1, 1.0, 10.0])
    assert np.allclose(S.c2(1e-6, g), np.sqrt((2 * g + 3) / (6 * g + 6)), rtol=1e-6)
    assert abs(float(S.c2(2.0, 0.0199 / 2)) - float(S.c2(2.0, 0.0201 / 2))) < 1e-5  # series/exact switch at B = 0.02


def test_ion_flux_maximum_matches_benilov_cunha_2002_fig3():
    """Ar, 1 bar, Th = 4000 K: j_i(Te) peaks at 2.35e7 A/m^2 at Te = 3.7 eV (BC Fig. 3 and text; Benilov 2008 Fig. 5)."""
    te = np.geomspace(1.0, 20.0, 400) * S.EV
    n, f, *_ = S.ionization_layer(te, 4000.0, 101325.0)
    ji = S.QE * n * f * np.sqrt(S.KB * (4000.0 + te) / S.MI)
    k = ji.argmax()
    print("ji max", ji[k], "at", te[k] / S.EV)
    assert abs(ji[k] / 2.35e7 - 1) < 0.05 and abs(te[k] / S.EV - 3.7) < 0.3


@pytest.mark.parametrize("u, tw_max, q_max, tw_zero", [(10.0, 4010.0, 0.243e8, 4290.0), (12.0, 4160.0, 0.915e8, 4490.0),
                                                       (14.0, 4210.0, 1.875e8, 4560.0)])
def test_q_of_tw_matches_benilov_cunha_2002_fig5a(u, tw_max, q_max, tw_zero):
    """W in Ar at 1 bar, solid curves of BC Fig. 5(a), read off: Tw of the maximum of q_p, its height, and Tw where q_p
    changes sign. Reading error +-15 K and +-0.01e8 W/m^2; tolerance 60 K and 10 %."""
    a, b, c = _peak_and_zero(u, np.linspace(3500, 4900, 281), **BC)
    print(u, "peak", a, b, "zero", c)
    assert abs(a - tw_max) < 60 and abs(b / q_max - 1) < 0.10 and abs(c - tw_zero) < 60


def test_current_components_match_benilov_cunha_2002_fig2a_and_text():
    """U = 10 V, BC Fig. 2(a) read off: currents at Tw = 4300 K (log axis, +-5 %; tolerance 15 %) and U_i at 3000 and
    4300 K (+-0.05 V; tolerance 0.1 V). The currents at 3000 K are not used: there the curves are too steep to read, and
    the emission read off (1.9e5 A/m^2) is 15 % above the Richardson-Schottky value of the paper's own A, A_R and dA
    (1.67e5 A/m^2). Schottky correction
    from the BC text: 0.13 and 0.23 eV at 3500 and 4300 K for U = 10 V, 0.29 and 0.35 eV for U = 25 V (tolerance 0.02 eV)."""
    o = {k: np.asarray(v) for k, v in S.layer(np.array([3000.0, 4300.0]), 10.0, **BC).items()}
    for key, v in dict(j=6.9e7, emission=1.0e8, back=3.9e7, ions=1.0e7).items():
        assert abs(o[key][1] / v - 1) < 0.15, (key, o[key][1], v)
    assert np.allclose(10.0 - o["ud"], [5.23, 4.27], atol=0.1)  # U_i, read off
    tw = np.array([3500.0, 4300.0])
    for u, da in ((10.0, [0.13, 0.23]), (25.0, [0.29, 0.35])):
        d = S.layer(tw, u, **BC)["schottky"]
        assert np.allclose(d, da, atol=0.02), (u, d)


def test_q_of_tw_matches_benilov_2008_fig6a_at_10_volts():
    """Default model (BCN form, Th = Tw), net q = q_p - eps sigma Tw^4 for W in Ar at 1 bar and U = 10 V, Benilov 2008
    Fig. 6(a), read off: maximum 0.14e8 W/m^2 at 3.98 kK, sign change at 4.18 kK. The emissivity of that figure is not
    stated; eps(T) of tungsten from arc.py is used (it lowers the peak by about 5e6 W/m^2, a third of it). Tolerance
    60 K and 15 %."""
    tw = np.linspace(3500, 4600, 221)
    eps = -0.0266 + 1.8197e-4 * tw - 2.1946e-8 * tw**2
    q = np.asarray(S.layer(tw, 10.0, **W)["q"]) - eps * 5.670374419e-8 * tw**4
    k, z = q.argmax(), np.where((q[:-1] > 0) & (q[1:] <= 0))[0][0]
    print("peak", tw[k], q[k], "zero", tw[z])
    assert abs(tw[k] - 3980) < 60 and abs(q[k] / 0.14e8 - 1) < 0.15 and abs(tw[z] - 4180) < 60


@pytest.mark.xfail(strict=True, reason="Benilov 2008 Fig. 6(a) at U = 15 V peaks near 4.00 kK and changes sign near "
                   "4.31 kK; this implementation (either form, Th = Tw or 4000 K) gives about 4.19 and 4.59 kK with the "
                   "same height; the settings of that figure are not stated")
def test_q_of_tw_matches_benilov_2008_fig6a_at_15_volts():
    tw = np.linspace(3500, 4900, 281)
    a, b, c = _peak_and_zero(15.0, tw, **W)
    assert abs(a - 4000) < 60 and abs(c - 4310) < 60


GRAD = {k: jax.jit(jax.grad(lambda x, y, k=k: S.layer(x, y, **THW)[k], argnums=(0, 1))) for k in ("j", "q")}


@pytest.mark.parametrize("tw, u", [(3200.0, 9.0), (3800.0, 15.0), (4300.0, 30.0)])
def test_gradients_match_finite_differences(tw, u):
    """jax.grad of j and q in Tw and U (thoriated tungsten, so the cooling and emission work functions differ) against
    central differences with steps 0.05 K and 1 mV."""
    f = lambda x, y: np.array([float(S.layer(x, y, **THW)[k]) for k in ("j", "q")])
    fd = np.stack([(f(tw + 0.05, u) - f(tw - 0.05, u)) / 0.1, (f(tw, u + 1e-3) - f(tw, u - 1e-3)) / 2e-3], 1)
    ad = np.array([[float(g) for g in GRAD[k](tw, u)] for k in ("j", "q")])
    print(ad, fd)
    assert np.allclose(ad, fd, rtol=1e-4)


def test_interpolated_table_agrees_with_the_layer():
    """Bilinear table on 25 K x 0.25 V steps: j within 1 %, Te within 1 %, q within 1 % of j U, inside the region where the
    layer solution exists."""
    tab = S.table(np.arange(1500.0, 5000.1, 25.0), np.arange(3.0, 60.01, 0.25), **W)
    rng = np.random.default_rng(1)
    tw, u = rng.uniform(1500, 5000, 300), rng.uniform(6, 60, 300)
    a, b = S.interpolate(tab, tw, u), S.layer(tw, u, **W)
    ok = np.asarray(b["plasma"]) > 1 - 1e-12
    ej = np.abs(np.asarray(a["j"]) / np.asarray(b["j"]) - 1)[ok]
    et = np.abs(np.asarray(a["te"]) / np.asarray(b["te"]) - 1)[ok]
    eq = (np.abs(np.asarray(a["q"]) - np.asarray(b["q"])) / (np.asarray(b["j"]) * u))[ok]
    print("interp errors", ej.max(), et.max(), eq.max())
    assert ej.max() < 0.01 and et.max() < 0.01 and eq.max() < 0.01
    g = jax.grad(lambda x: S.interpolate(tab, x, 12.0)["j"])(3700.0)
    assert np.isfinite(g) and g > 0
