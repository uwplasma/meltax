"""Properties of Ti-6Al-4V, the hearth contact and aluminium vapour, in SI units.

Every entry is ``(value, low, high, source)``. The source ends with ``[read]`` when the
number was read in the cited text, ``[summary]`` when it comes from a search summary of
a paper that could not be opened, and ``[assumed]`` when no source was found. See
results/pool/ASSUMPTIONS.md.
"""
import numpy as np

P = {
    "T_sol": (1878.0, 1873.0, 1926.5, "Mills 2002 as tabulated in arXiv:2206.04799 Table 4 [read, secondary]"),
    "T_liq": (1928.0, 1923.0, 1946.5, "Mills as tabulated in arXiv:2206.04799 [read, secondary]; 1923 K (Boivineau 2006 as adopted by Schmon 2016 [read]); 1943 K (Li et al. 2006 [read])"),
    "rho": (4127.0, 4084.0, 4127.0, "Li, Johnson & Rhim 2006, APL 89, 111913: 4123-0.254(T-1943), +-1% [read]; Schmon 2016 thesis (TU Graz) eq. 5.8: 4955-0.452 T, +-3%, 2046-2592 K, extrapolated to 1928 K [read]"),
    "beta": (6.05e-5, 6.05e-5, 1.11e-4, "Li et al. 2006 near the melting point [read]; 0.452/4084 from Schmon 2016 [read]"),
    "mu": (4.0e-3, 3.2e-3, 5.7e-3, "Mohr et al. 2020, about 4 mPa s at T_liq [summary]; Wunderlich 2008 4.76 mPa s +-20% [summary]"),
    "k_liq": (30.0, 29.0, 37.0, "29 arXiv:2206.04799 [read, secondary]; 33.4-34.6 Materials 12, 2052 Table 2 [read, secondary]"),
    "k_sol": (24.6, 21.0, 28.0, "1.57+1.6e-2 T-1e-6 T^2 (T in C) at 1600 C, Materials 12, 2052 Table 2 [read, secondary]"),
    "k_300": (7.0, 6.6, 7.3, "handbook room-temperature value [assumed, not opened]"),
    "cp_sol": (770.0, 729.0, 826.0, "Cezairliyan, McClure & Taylor 1977, J. Res. NBS 81A, 251, Table 2, 1450-1850 K [read]"),
    "cp_liq": (830.0, 730.0, 930.0, "730 arXiv:2206.04799, 794 Materials 15, 820 [read, secondary]; literature scatter 18% per Watanabe et al. 2025 abstract [read]"),
    "latent": (2.9e5, 2.86e5, 3.3e5, "290 kJ/kg arXiv:2206.04799 [read, secondary]; 330 attributed to Boivineau 2006 [summary]"),
    "sigma_e": (6.3e5, 5.7e5, 6.4e5, "158 uOhm cm liquid, Mohr 2020 [summary]; 174.6 uOhm cm solid at 1850 K, Cezairliyan 1977 [read]"),
    "gamma": (1.493, 1.485, 1.53, "Mohr et al. 2020, 1.493-1.9e-4 (T-1933) N/m [summary]"),
    "dgamma_dT": (-1.9e-4, -2.6e-4, -1.4e-4, "Mohr et al. 2020 +-0.5e-4 [summary]; -2.6e-4 arXiv:2206.04799 [read, secondary]"),
    "emissivity": (0.30, 0.23, 0.40, "0.23 Materials 15, 820 Table 1 [read, secondary]; upper bound [assumed]"),
    "h_contact": (3.0e3, 3.75e2, 1.0e4, "375 W/m2K mould wall, Materials 15, 820 [read]; 4e3-2.5e4 pressed solid contacts [summary]"),
    "arc_efficiency": (0.67, 0.60, 0.80, "Nasiri et al. 2014, 0.67+-0.04 DCEN [summary]; mean 0.77, Stenbacka review [summary]"),
    "arc_voltage": (13.0, 11.0, 16.0, "13.3 V for a 100 A, 10 mm argon arc (Hsu et al. as quoted in arXiv:2201.05383) [summary]; AlloyBot value unpublished"),
    "sigma_q": (2.5e-3, 1.5e-3, 4.0e-3, "Gaussian anode heat-flux radius; Tsai & Eagar 1985 report it grows with arc length; number [assumed]"),
    "sigma_j": (2.0e-3, 1.2e-3, 3.0e-3, "Gaussian anode current radius [assumed], narrower than sigma_q as in Tsai & Eagar 1985"),
    "gamma_Al": (0.044, 0.028, 0.063, "Choi et al. 0.044-0.0495 and Powell et al. 0.063, quoted in Materials 15, 820 [read]; 0.028 [summary]"),
    "x_Al": (0.102, 0.100, 0.107, "6 wt.% Al in Ti-6Al-4V converted to mole fraction"),
    "darcy": (1.0e7, 1.0e5, 1.0e8, "mushy-zone constant of Voller & Prakash 1987 [assumed, numerical]"),
    "T_water": (300.0, 290.0, 350.0, "cooling water [assumed]"),
}
V = {k: v[0] for k, v in P.items()}
T_BOIL = 3533.0  # K, arXiv:2206.04799 Table 4 [read, secondary]
G, SB, MU0, R_GAS, M_AL = 9.81, 5.670374419e-8, 4e-7 * np.pi, 8.314462618, 26.9815e-3


def al_vapour_pressure(T):
    """Pure liquid Al, Pa. Alcock, Itkin & Horrigan 1984: log10(p/atm) = 5.911 - 16211/T, fitted to 2500 K."""
    return 101325.0 * 10.0 ** (5.911 - 16211.0 / T)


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
