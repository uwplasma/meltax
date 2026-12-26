"""Properties of Ti-6Al-4V, the hearth contact and aluminium vapour, in SI units.

Every entry is ``(value, low, high, source)``. The source ends with ``[read]`` when the
number was read in the cited text, ``[summary]`` when it comes from a search summary of
a paper that could not be opened, and ``[assumed]`` when no source was found.
"""
import numpy as np

P = {
    "T_sol": (1878.0, 1873.0, 1926.5, "Mills 2002 as tabulated in arXiv:2206.04799 Table 4 [read, secondary]"),
    "T_liq": (1928.0, 1923.0, 1946.5, "Mills as tabulated in arXiv:2206.04799 [read, secondary]; 1923 K (Boivineau 2006 as adopted by Schmon 2016 [read]); 1943 K (Li et al. 2006 [read])"),
    "rho": (4127.0, 4084.0, 4127.0, "Li, Johnson & Rhim 2006, APL 89, 111913: 4123-0.254(T-1943), +-1% [read]; Schmon 2016 thesis (TU Graz) eq. 5.8: 4955-0.452 T, +-3%, 2046-2592 K, extrapolated to 1928 K [read]"),
    "beta": (6.05e-5, 6.05e-5, 1.11e-4, "Li et al. 2006 near the melting point [read]; 0.452/4084 from Schmon 2016 [read]"),
    "mu": (4.0e-3, 3.25e-3, 8.0e-3, "Mohr et al. 2020 (ISS-EML, open access full text): 5-8 mPa s at 1700-1850 K undercooled, about 4 mPa s at T_liq by Arrhenius extrapolation [read]; 3.25 mPa s simulation input of arXiv:2207.12259 [read, secondary]"),
    "k_liq": (30.0, 29.0, 37.0, "29.8 Wiedemann-Franz at 1933 K, Mohr 2020 [read]; 33.3 at 1919 K (Mills, cited by Mohr); 33.4 arXiv:2207.12259 [read, secondary]; 29 arXiv:2206.04799 [read, secondary]"),
    "k_sol": (24.6, 21.0, 28.0, "1.57+1.6e-2 T-1e-6 T^2 (T in C) at 1600 C, Materials 12, 2052 Table 2 [read, secondary]"),
    "k_300": (7.0, 6.6, 7.3, "handbook room-temperature value [assumed, not opened]"),
    "cp_sol": (770.0, 729.0, 826.0, "Cezairliyan, McClure & Taylor 1977, J. Res. NBS 81A, 251, Table 2, 1450-1850 K [read]"),
    "cp_liq": (830.0, 730.0, 930.0, "930+-20 undercooled liquid, Mohr 2020 [read]; 830 Mills as cited by Mohr; 831 arXiv:2207.12259 [read, secondary]; 730 arXiv:2206.04799 [read, secondary]"),
    "latent": (2.9e5, 2.86e5, 3.3e5, "286 kJ/kg arXiv:2207.12259 and Materials 12, 2052 [read, secondary]; 290 arXiv:2206.04799 [read, secondary]; 330 attributed to Boivineau 2006 [summary]"),
    "sigma_e": (6.3e5, 5.7e5, 6.4e5, "liquid (180.8-1.12e-2 T) uOhm cm, 158+-2 at T_liq, Mohr 2020 [read]; 174.6 uOhm cm solid at 1850 K, Cezairliyan 1977 [read]"),
    "gamma": (1.493, 1.353, 1.497, "Mohr et al. 2020, (1.493+-0.008)-(1.9+-0.5)e-4 (T-1933 K) N/m, ISS [read]; 1.353 ground EML and 1.497 parabolic flight, Mohr Table 2 [read]"),
    "dgamma_dT": (-1.9e-4, -2.6e-4, -1.4e-4, "Mohr et al. 2020, -(1.9+-0.5)e-4 N/m/K, five ISS cycles [read]; -2.6e-4 arXiv:2206.04799 [read, secondary]"),
    "emissivity": (0.39, 0.30, 0.45, "hemispherical total emittance 0.39 (s.d. 2 %, +-5 %) of solid Ti-6Al-4V at 1700-1900 K, normal spectral 0.395 at the melting point, Cezairliyan, McClure & Taylor 1977, J. Res. NBS 81A, 251 [read]; no liquid value found (Mohr 2020 measured it, figure only [read]); range [assumed]"),
    "emissivity_liquid": (0.32, 0.25, 0.36, "total hemispherical, undercooled liquid 0.25-0.32 at 1710-1890 K read from Mohr et al. 2020 Fig. 4b [read, figure]; no value in their text"),
    "h_contact": (1.0e4, 3.0e2, 1.0e5, "1e4-1e5 liquid Cu splat on a cold metal substrate, 1e3-1e4 after solid contact, Wang & Matthys, OSTI 462604 [read, abstract]; 300 VAR Ti ingot bottom, arXiv:cond-mat/0506314 [read]; 140 radiation-only VAR gap, Hosamani thesis 1988 [read]; 375 mould wall, Materials 15, 820 [read]"),
    "arc_efficiency": (0.67, 0.60, 0.90, "GTA DCEN calorimetry: review mean 0.77+-0.07, range 0.36-0.90, Stenbacka, Soldagem & Inspecao 18 (2013) [read]; 0.80-0.90 to a water-cooled Cu anode, Wilkinson & Milner 1960 [read, abstract]; 0.6 at 100 A, 12 V, Tsai & Eagar 1984 conference paper [read]"),
    "arc_voltage": (13.0, 11.0, 16.0, "13.3 V for a 200 A, 10 mm argon arc (11.2 V at 100 A) (Hsu et al. as quoted in arXiv:2201.05383) [summary]; AlloyBot value unpublished"),
    "sigma_q": (2.5e-3, 1.5e-3, 4.0e-3, "Gaussian anode heat-flux radius; Tsai & Eagar 1985 report it grows with arc length; number [assumed]"),
    "sigma_j": (2.0e-3, 1.2e-3, 3.0e-3, "Gaussian anode current radius [assumed], narrower than sigma_q as in Tsai & Eagar 1985"),
    "gamma_Al": (0.044, 0.028, 0.063, "Choi et al. 0.044-0.0495 and Powell et al. 0.063, quoted in Materials 15, 820 [read]; 0.028 [summary]"),
    "darcy": (1.0e7, 1.0e5, 1.0e8, "mushy-zone constant of Voller & Prakash 1987 [assumed, numerical]"),
    "T_water": (300.0, 290.0, 350.0, "cooling water [assumed]"),
}
V = {k: v[0] for k, v in P.items()}
WT = {"Ti": (90.0, 47.867e-3), "Al": (6.0, 26.9815e-3), "V": (4.0, 50.9415e-3)}  # nominal wt.% and molar mass, kg/mol
X = {k: (w / m) / sum(w2 / m2 for w2, m2 in WT.values()) for k, (w, m) in WT.items()}  # mole fractions: Ti 0.862, Al 0.102
V["x_Al"] = X["Al"]
G, SB, MU0, R_GAS, M_AL = 9.81, 5.670374419e-8, 4e-7 * np.pi, 8.314462618, 26.9815e-3


# log10(p/atm) = A + B/T for the liquid, Alcock, Itkin & Horrigan, Can. Metall. Q. 23, 309 (1984), fitted for
# 1e-15 to 1e-3 atm (so to about 1800 K for Al, 2500 K for Ti) and extrapolated above; coefficients as reproduced
# in the Caltech MMRC table "Vapor pressure of the metallic elements" [read, secondary]. Molar mass kg/mol,
# activity = mole fraction x activity coefficient in Ti-6Al-4V (Ti taken as ideal).
VAPOUR = {"Al": (5.911, -16211.0, M_AL, V["gamma_Al"] * V["x_Al"]), "Ti": (6.358, -22747.0, 47.867e-3, X["Ti"])}


def al_vapour_pressure(T):
    """Pure liquid Al, Pa."""
    return 101325.0 * 10.0 ** (VAPOUR["Al"][0] + VAPOUR["Al"][1] / T)


GAMMA_V = 5.0 / 3.0  # monatomic vapour


def knight(M):
    """Knight (1979, AIAA J. 17, 519) jump conditions across the Knudsen layer of a monatomic vapour leaving its liquid
    with Mach number M (0..1) at the layer edge: T_e/T_s, p_e/p_s, and the net mass flux as a fraction of the one-sided
    Hertz-Knudsen-Langmuir flux (unit accommodation). At M = 1: 0.669, 0.206, 0.816 (18 % recondenses)."""
    import jax.numpy as jnp
    from jax.scipy.special import erfc

    m = M * np.sqrt(GAMMA_V / 2)
    a = np.sqrt(np.pi) * (GAMMA_V - 1) / (GAMMA_V + 1) * m / 2
    t = (jnp.sqrt(1 + a * a) - a) ** 2
    e = jnp.exp(m * m) * erfc(m)
    rho = ((m * m + 0.5) * e - m / np.sqrt(np.pi)) / jnp.sqrt(t) + 0.5 / t * (1 - np.sqrt(np.pi) * m * e)
    return t, rho * t, rho * M * jnp.sqrt(2 * np.pi * GAMMA_V * t)


def _knudsen(T, film, p, T_gas, D0, species, sherwood, iterations=6):
    """Equilibrium vapour pressures p_i, total vapour molar flux N (mol m^-2 s^-1), edge Mach number and edge pressure.

    The Knudsen layer (``knight``) feeds a Stefan-flow film of molar conductance g = D/(R T_gas film) carrying the vapour
    from its edge partial pressure p_e to zero: F(M) n_L = g p ln(p/(p - p_e)), p_e = p_s (p_e/p_s)(M), solved as
    p_e = p (1 - exp(-F n_L/(g p))) (well conditioned when the film saturates), n_L = sum p_i/sqrt(2 pi
    R T M_i). The residual increases with M: safeguarded Newton on [0, 1] from the linear-layer guess (M = 1: choked), and
    one more Newton step carries the derivative. film 0 or None: no transport resistance, so the layer is choked (vacuum)."""
    import jax
    import jax.numpy as jnp

    table = VAPOUR if species is None else species
    if sherwood is not None:  # (Sh, L): mass-transfer coefficient Sh D/L, i.e. film = L/Sh
        film = sherwood[1] / sherwood[0]
    # exponent held at -100 (about 150 K here, flux under 1e-98 W/m^2): p_s would underflow to 0 and p/p_s = inf give NaN
    pv = {name: act * 101325.0 * 10.0 ** jnp.maximum(A + B / T, -100.0) for name, (A, B, mm, act) in table.items()}
    ps = sum(pv.values())
    nL = sum(pv[n] / jnp.sqrt(2 * np.pi * R_GAS * T * table[n][2]) for n in table)
    gp = D0 * (T_gas / 1000.0) ** 1.75 * 101325.0 / (R_GAS * T_gas * jnp.asarray(film)) if film is not None else np.inf  # g p, mol m^-2 s^-1; 0: inf

    q, k = p / ps, nL / gp  # the two groups: ambient over vapour pressure, Langmuir flux over film conductance

    def res(M):  # edge pressure the film needs for the Knight flux, minus Knight's edge pressure, over p_s; increasing
        _, r, F = knight(M)
        return -q * jnp.expm1(-F * k) - r

    def newton(i, b):  # safeguarded: kept inside the bracket
        M, lo, hi = b
        r, dr = jax.jvp(res, (M,), (jnp.ones_like(M),))
        lo, hi = jnp.where(r < 0, M, lo), jnp.where(r < 0, hi, M)
        n = M - r / jnp.where(dr > 0, dr, 1.0)
        return jnp.where(dr > 0, jnp.clip(n, lo, hi), 0.5 * (lo + hi)), lo, hi

    # initial guess: the root of the linear layer F = 3.24 M, p_e/p_s = 1 - 1.94 M with the film, q (1 - exp(-3.24 k M)) =
    # 1 - 1.94 M; concave and increasing, so Newton from M = 0 approaches it from below
    M0 = jnp.zeros_like(ps)
    for _ in range(6):
        e = jnp.exp(-3.24 * k * M0)
        M0 = M0 - (q * (1 - e) - 1 + 1.94 * M0) / (3.24 * k * q * e + 1.94)
    M0 = jax.lax.stop_gradient(jnp.clip(M0, 0.0, 1.0))
    z = jnp.zeros_like(ps)
    Mb = jax.lax.fori_loop(0, iterations, newton, (M0, z, z + 1.0))[0]
    choked = jax.lax.stop_gradient(res(z + 1.0) <= 0)
    Mb = jax.lax.stop_gradient(jnp.where(choked, 1.0, Mb))
    r, dr = jax.jvp(res, (Mb,), (jnp.ones_like(Mb),))
    step = jnp.where(choked, 0.0, -r / jnp.where(choked, 1.0, dr))
    M = Mb + step - jax.lax.stop_gradient(step)
    _, rp, F = knight(M)
    return table, pv, ps, nL, F * nL, M, rp * ps


def evaporation(T, film=None, p=101325.0, T_gas=3000.0, D0=1.0e-4, species=None, sherwood=None):
    """Mass flux (kg m^-2 s^-1) per species and total heat flux (W m^-2) leaving a surface at T into argon at p.

    ``film=None``: the Hertz-Knudsen-Langmuir vacuum bound, p_i sqrt(M_i/(2 pi R T)). Otherwise one law for every
    T (``_knudsen``): Knight's kinetic layer in series with a Stefan-flow film of thickness ``film`` (m), or L/Sh for
    ``sherwood`` = (Sh, L), with D = D0 (T_gas/1000 K)^1.75 (1 atm/p) [assumed]. Well below boiling it is the film law
    g p_i phi(x), phi = -ln(1 - x)/x, x = p_s/p; above, p_e -> p and the flux is Knight's fraction F(M) of Langmuir with
    p_e/p_s = p/p_s; smooth and increasing in T, choked (M = 1, F = 0.816) only near p_s = 4.85 p. The molar flux splits
    as theta n_i/n_L + (1 - theta) p_i/p_s with theta = M [assumed]: partial pressures in the film limit, Langmuir at M = 1.
    Calibrated: vapour-pressure fits and the Al activity coefficient. Assumed: the film thickness (or Sherwood number), the
    main unknown with D0. A measurement that fixes it: alloy composition before and after melting at known power and time.
    The latent heat is the Clausius-Clapeyron value ln(10) R |B| / M of the same fit. ``species``: table in VAPOUR layout.
    """
    import jax.numpy as jnp

    table = VAPOUR if species is None else species
    if film is None and sherwood is None:
        flux = {n: act * 101325.0 * 10.0 ** (A + B / T) * jnp.sqrt(mm / (2 * np.pi * R_GAS * T)) for n, (A, B, mm, act) in table.items()}
    else:
        table, pv, ps, nL, N, M, _ = _knudsen(T, film, p, T_gas, D0, species, sherwood)
        theta = M
        flux = {n: N * mm * (theta * pv[n] / jnp.sqrt(2 * np.pi * R_GAS * T * mm) / nL + (1 - theta) * pv[n] / ps) for n, (A, B, mm, act) in table.items()}
    heat = sum(flux[name] * np.log(10.0) * R_GAS * abs(table[name][1]) / table[name][2] for name in table)
    return flux, heat


def recoil(T, film=None, p=101325.0, T_gas=3000.0, D0=1.0e-4, species=None, sherwood=None):
    """Vapour recoil on the surface net of the ambient, Pa, from the same Knight solution as ``evaporation``.

    Convention: in the film the vapour partial pressure p_e and the argon make up the ambient p, so the net load is the
    vapour momentum flux rho_e u_e^2 = gamma p_e M^2: O(M^2), negligible below boiling, -> gamma p M^2 above. With no film
    (vacuum) it is the whole p_e (1 + gamma M^2) = 0.550 p_s (Anisimov 1968: 0.54-0.56 p_s)."""
    *_, M, pe = _knudsen(T, film, p, T_gas, D0, species, sherwood)
    return pe * (GAMMA_V * M**2 + (0.0 if (film or sherwood is not None) else 1.0))  # film concrete here


def vapour_pressure(T, species=None):
    """Summed partial pressure of the alloy's vapour at T, Pa (the table of ``evaporation``)."""
    table = VAPOUR if species is None else species
    return sum(act * 101325.0 * 10.0 ** (A + B / T) for A, B, mm, act in table.values())


def boiling_point(p=101325.0, species=None):
    """Temperature at which the summed partial pressures of the alloy's vapour reach p, K."""
    from scipy.optimize import brentq

    table = VAPOUR if species is None else species
    return brentq(lambda T: sum(act * 101325.0 * 10.0 ** (A + B / T) for A, B, mm, act in table.values()) - p, 1500.0, 8000.0)


def al_flux_vacuum(T, gamma_al=V["gamma_Al"], x_al=V["x_Al"]):
    """Hertz-Knudsen-Langmuir Al mass flux, kg m^-2 s^-1: the upper bound, reached only in vacuum."""
    return gamma_al * x_al * al_vapour_pressure(T) * np.sqrt(M_AL / (2 * np.pi * R_GAS * T))


def al_flux_diffusion(T, delta, p=101325.0, T_gas=3000.0, D0=1.0e-4):
    """Al flux limited by diffusion through an argon film of thickness ``delta`` at pressure ``p``.

    D = D0 (T_gas/1000 K)^1.75 (1 atm/p) with D0 = 1e-4 m^2/s an order-of-magnitude Chapman-Enskog
    value for a metal atom in argon [assumed]; flux = D M p_Al/(R T_gas delta).
    """
    D = D0 * (T_gas / 1000.0) ** 1.75 * 101325.0 / p
    return D * M_AL * V["gamma_Al"] * V["x_Al"] * al_vapour_pressure(T) / (R_GAS * T_gas * delta)


T_BOIL = boiling_point()  # K, where the Ti + Al partial pressures of the fits above sum to 1 atm (about 3585 K);
# arXiv:2206.04799 Table 4 lists 3533 K [read, secondary]


SAHOO_FES = dict(A=4.3e-4, Gamma_s=1.3e-8, k1=3.18e-3, dH0=-1.662e8)  # Fe-S, Sahoo, DebRoy & McNallan 1988, as tabulated
# in arXiv:2011.07415 Table 2 [read, secondary]; Gamma_s in kmol/m2, dH0 in J/kmol, sulphur activity in wt.%


def dgamma_dT_sahoo(T, a_s, A=SAHOO_FES["A"], Gamma_s=SAHOO_FES["Gamma_s"], k1=SAHOO_FES["k1"], dH0=SAHOO_FES["dH0"]):
    """d gamma/dT of gamma = gamma_m - A (T - T_m) - R T Gamma_s ln(1 + K a_s), K = k1 exp(-dH0/(R T)), N/m/K.

    Positive below a critical temperature (about 2100 K for 0.022 wt.% S) and negative above. Works on jax arrays."""
    import jax.numpy as jnp

    R = 8314.462618  # J/(kmol K)
    Ka = k1 * jnp.exp(-dH0 / (R * T)) * a_s
    return -A - R * Gamma_s * jnp.log1p(Ka) - Ka / (1 + Ka) * Gamma_s * dH0 / T


def emissivity(T, v=None):
    """Total hemispherical emittance: the solid value below the solidus, the liquid value above the liquidus, linear between."""
    import jax.numpy as jnp

    v = V if v is None else v
    w = jnp.clip((T - v["T_sol"]) / (v["T_liq"] - v["T_sol"]), 0.0, 1.0)
    return v["emissivity"] + w * (v.get("emissivity_liquid", v["emissivity"]) - v["emissivity"])


def radiation(T, v=None):
    """Net grey radiation to the surroundings, W/m2: water-cooled walls at T_water, a fraction ``lid_view`` of the view
    taken by a lid at ``T_lid`` (vapour-containment lid; default none)."""
    v = V if v is None else v
    env = (1 - v.get("lid_view", 0.0)) * v["T_water"] ** 4 + v.get("lid_view", 0.0) * v.get("T_lid", v["T_water"]) ** 4
    return emissivity(T, v) * SB * (T**4 - env)


# Pure liquid elements for binary composition runs: melting point K, molar latent heat J/mol, molar mass kg/mol, liquid
# density at the melting point kg/m3, surface tension at the melting point N/m and its temperature derivative N/m/K.
# Melting points, latent heats and molar masses: CRC Handbook values [summary]; liquid density and surface tension:
# electrostatic-levitation values as compiled by Ishikawa & Paradis, Crystals 7, 309 (2017) (Ti, Nb, Ta) and Keene,
# Int. Mater. Rev. 38, 157 (1993) / Assael et al., JPCRD 35, 285 (2006) (Al) [summary, not opened: to verify].
ELEMENTS = {"Ti": (1941.0, 14.15e3, 47.867e-3, 4110.0, 1.557, -1.56e-4),
            "Al": (933.5, 10.71e3, 26.9815e-3, 2375.0, 0.871, -1.55e-4),
            "Nb": (2750.0, 30.0e3, 92.906e-3, 7580.0, 1.937, -1.99e-4),
            "Ta": (3290.0, 36.57e3, 180.948e-3, 14600.0, 2.150, -2.1e-4)}


def mole_fraction(c, A, B):
    """Mole fraction of B from its mass fraction c in an A-B alloy."""
    return c / ELEMENTS[B][2] / (c / ELEMENTS[B][2] + (1 - c) / ELEMENTS[A][2])


def lens(T, A, B):
    """Ideal-solution liquidus and solidus mole fractions of B at T: ln(x_s,i/x_l,i) = (L_i/R)(1/T - 1/T_i) for both
    species, so x_l = (1 - K_A)/(K_B - K_A), x_s = K_B x_l. Valid between the two melting points; an isomorphous diagram."""
    import jax.numpy as jnp

    K = [jnp.exp(ELEMENTS[e][1] / R_GAS * (1 / T - 1 / ELEMENTS[e][0])) for e in (A, B)]
    xl = (1 - K[0]) / (K[1] - K[0])
    return xl, K[1] * xl


def butler(T, x, A, B, iterations=60):
    """Surface tension of an ideal A-B liquid with bulk mole fraction x of B (Butler 1932):
    gamma = gamma_A + (R T/S_A) ln((1 - x_s)/(1 - x)) = gamma_B + (R T/S_B) ln(x_s/x), molar surface area
    S_i = 1.091 N_A^(1/3) V_i^(2/3) (Tanaka, Hack, Iida & Hara 1996, liquid metals). The surface fraction x_s is bisected in
    logit space; its derivative is that of the implicit function theorem. At x = 0 and 1 the derivative is the one-sided
    one; outside, value and derivative are those of a constant x. Works on jax arrays."""
    import jax
    import jax.numpy as jnp

    g = {e: ELEMENTS[e][4] + ELEMENTS[e][5] * (T - ELEMENTS[e][0]) for e in (A, B)}
    S = {e: 1.091 * 6.02214076e23 ** (1 / 3) * (ELEMENTS[e][2] / ELEMENTS[e][3]) ** (2 / 3) for e in (A, B)}
    held = jnp.clip(x, 1e-12, 1 - 1e-12)
    x = jnp.where((x >= 0) & (x <= 1), x + jax.lax.stop_gradient(held - x), held)  # held constant outside 0 to 1
    res = lambda s: g[A] + R_GAS * T / S[A] * jnp.log((1 - s) / (1 - x)) - g[B] - R_GAS * T / S[B] * jnp.log(s / x)  # decreasing in s

    def step(i, b):
        mid = 0.5 * (b[0] + b[1])
        up = res(1 / (1 + jnp.exp(-mid))) > 0
        return jnp.where(up, mid, b[0]), jnp.where(up, b[1], mid)

    def bisect(_, q):
        lo, hi = jax.lax.fori_loop(0, iterations, step, (q - 40.0, q + 40.0), unroll=10)
        return 0.5 * (lo + hi)

    def root(q):  # the same balance for the derivative; q is a constant where the bisection ends without a root, at -40 or where 1 - s rounds to zero
        r = g[A] - g[B] - R_GAS * T * ((jax.nn.softplus(q) + jnp.log(1 - x)) / S[A] - (jax.nn.softplus(-q) + jnp.log(x)) / S[B])
        return jnp.where((q > -39.9) & (1 / (1 + jnp.exp(-q - 0.1)) < 1), r, q)

    s = 1 / (1 + jnp.exp(-jax.lax.custom_root(root, jnp.zeros_like(x * T), bisect, lambda f, y: y / f(jnp.ones_like(y)))))
    # the two sides are equal at the root; take the one whose logarithm is better conditioned
    return jnp.where(x < 0.5, g[A] + R_GAS * T / S[A] * jnp.log((1 - s) / (1 - x)), g[B] + R_GAS * T / S[B] * jnp.log(s / x))
