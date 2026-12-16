"""Variant gas tables for single-change runs: the conductivity implied by Hsu, Etemadi and Pfender (J. Appl. Phys. 54,
1293, 1983), and the net emission of Menart and Malik (J. Phys. D 35, 867, 2002).

The paper prints no property values (its refs. 12 and 13: Evans and Tankin radiation, Hsu and Pfender 1981 transport).
On the axis, sigma = J_x / E; J_x and E are read from Fig. 7 (p. 1296) and T from Fig. 6 (p. 1296), 200 A, 10 mm, at the
same axial distances, from 300 dpi page images (axis ticks as scale). Our sigma is multiplied by the ratio of the two,
interpolated in T and held constant outside 14.85-20.83 kK. Writes meltax/data/argon_lte_1atm_hsusigma.npz (our
net emission, Cram) and argon_lte_1atm_hsu.npz (Evans and Tankin net emission, as Hsu used).

Menart and Malik, Fig. 2 (p. 871): pure argon, 1 atm, 0.03-2.5 um, lines and continuum, path length 0.1 cm; the
asterisk markers read at every 1 kK from a 300 dpi page image (+-0.03 decade). Our default (Cram 1985, Fig. 1(a), lines
only, 1 mm cylinder) agrees at 10 and 15 kK and is 2 to 3 times lower at 18-25 kK, where the continuum Cram leaves out
matters. Writes argon_lte_1atm_menart.npz; below 7 kK the default is scaled by the ratio at 7 kK.

Second ionisation. The tables above have no Ar2+ (see make_argon_table.py), which at 1 atm is 7 % of the heavy
particles at 22 kK and half of them at 26 kK. saha() gives the composition of Ar, Ar+, Ar2+ and electrons with the
partition functions of the lowest terms (NIST levels) and no lowering of the ionisation energies; without Ar2+ it
returns the density of the tables to four figures and their specific heat within 1 % up to 20 kK. Writes
argon_lte_1atm_ar2.npz: the Menart table with its density multiplied by the ratio of the two compositions, its
specific heat raised by their difference, and its enthalpy rebuilt as the integral of the specific heat. Viscosity,
thermal and electrical conductivity and net emission are NOT corrected: above about 21 kK they are still those of
singly ionised argon. Ar3+ (40.74 eV) is left out: 0.3 % of the heavy particles at 28 kK and 1.5 % at 30 kK, where
the specific heat is 4 % and 17 % low for it. Excitation energy (about 1 % of the specific heat) is left out too.

Complete table to 30 kK. ppfm() reads the 1 atm argon files of Vagnoni, Murphy and Ghedini (Entropy 28, 830, 2026;
data under CC BY 4.0, computed with PPFM, Zenodo record 17191785): density, specific heat, enthalpy, viscosity,
electrical conductivity, and the thermal conductivity as the sum of its electron, heavy-particle, reactive and
internal parts ("Traditional" transport files; the "Phenomenological" ones differ by under 2 %), every 100 K from 300 to 30000 K with the higher ions. The data
have no radiation, so the net emission stays that of the Menart table. Writes argon_lte_1atm_ppfm.npz with
`python arc_property_variants.py DIRECTORY`, DIRECTORY being the unpacked data set.
"""
import sys
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent
X_MM = [1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9]  # mm below the tip
T_AXIS = [20.83, 19.94, 18.93, 17.59, 16.80, 16.19, 15.73, 15.49, 15.24, 14.85]  # kK, Fig. 6
J_AXIS = [2.21, 1.67, 1.39, 1.02, 0.79, 0.69, 0.57, 0.48, 0.43, 0.40]  # 1e7 A/m^2, Fig. 7
E_AXIS = [2.35, 1.82, 1.55, 1.18, 0.95, 0.84, 0.72, 0.63, 0.56, 0.50]  # 1e3 V/m, Fig. 7


MENART_T = np.arange(7, 26) * 1e3  # K
MENART_LOG = [-1.75, -0.66, 0.30, 0.99, 1.63, 2.10, 2.53, 2.82, 3.05, 3.21, 3.31, 3.38, 3.45, 3.55, 3.62, 3.73, 3.85, 3.95, 4.01]  # log10 W cm^-3 sr^-1


KB, QE, ME, H = 1.380649e-23, 1.602176634e-19, 9.1093837015e-31, 6.62607015e-34
M_AR, E_ION = 39.948 * 1.66053906660e-27, (15.7596, 27.6297)  # kg; eV, Ar -> Ar+ and Ar+ -> Ar2+ (NIST)


def saha(T, pressure=101325.0, second=True):
    """Density, kg/m^3, specific enthalpy, J/kg (translation and ionisation), and the Ar2+ share of the heavy particles
    of argon in equilibrium at T, K (an array): Ar, Ar+, electrons and, with `second`, Ar2+."""
    T = np.asarray(T, float)
    b = QE / (KB * T)  # 1/eV
    q0 = 1.0 + 60.0 * np.exp(-11.6 * b)  # ground state and the 4s, 4p levels lumped at 11.6 eV
    q1 = 4.0 + 2.0 * np.exp(-0.1775 * b)  # 2P 3/2, 1/2
    q2 = 5.0 + 3.0 * np.exp(-0.1379 * b) + np.exp(-0.1947 * b) + 5.0 * np.exp(-1.737 * b) + np.exp(-4.124 * b)  # 3P 2, 1, 0; 1D; 1S
    lam = (2.0 * np.pi * ME * KB * T / H**2) ** 1.5
    s1 = 2.0 * lam * q1 / q0 * np.exp(-E_ION[0] * b)
    s2 = 2.0 * lam * q2 / q1 * np.exp(-E_ION[1] * b) * second
    n = pressure / (KB * T)
    lo, hi = np.full_like(T, 1.0), 0.75 * n  # electrons: at most two in three particles
    for _ in range(200):  # bisection on charge balance, which rises through zero once in n_e
        ne = np.sqrt(lo * hi)
        n0 = (n - ne) / (1.0 + s1 / ne + s1 * s2 / ne**2)
        more = n0 * s1 / ne + 2.0 * n0 * s1 * s2 / ne**2 > ne
        lo, hi = np.where(more, ne, lo), np.where(more, hi, ne)
    n1, n2 = n0 * s1 / ne, n0 * s1 * s2 / ne**2
    rho = M_AR * (n0 + n1 + n2)
    return rho, (2.5 * KB * T * n + QE * (n1 * E_ION[0] + n2 * sum(E_ION))) / rho, n2 / (n0 + n1 + n2)


def second_ionisation(d):
    """The table `d` with density, specific heat and enthalpy corrected for Ar2+ (see the module docstring)."""
    T, p, dT = d["T"], float(d["pressure"]), 1.0
    (r2, _, _), (r1, _, _) = saha(T, p), saha(T, p, False)
    cp2, cp1 = ((saha(T + dT, p, s)[1] - saha(T - dT, p, s)[1]) / (2 * dT) for s in (True, False))
    cp = d["cp"] + cp2 - cp1
    h = d["h"][0] + np.concatenate([[0.0], np.cumsum(0.5 * (cp[1:] + cp[:-1]) * np.diff(T))])
    return dict(d, rho=d["rho"] * r2 / r1, cp=cp, h=h)


def ppfm(directory, d):
    """The table `d` with the thermodynamic and transport properties of the PPFM data set in `directory`."""
    read = lambda sub: np.loadtxt(next(Path(directory).glob(sub)), delimiter=",", skiprows=1, encoding="utf-8")
    th, tr = read("Thermodynamic Properties/Argon/*Thermodynamics 1 atm.csv"), read("Transport Properties/Argon/Traditional/*Transport 1 atm.csv")
    assert np.array_equal(th[:, 0], d["T"]) and np.array_equal(tr[:, 0], d["T"])
    return dict(d, rho=th[:, 1], cp=th[:, 2], h=th[:, 3], k=tr[:, 1:5].sum(1), mu=tr[:, 5], sigma=tr[:, 6])


def hsu_sigma():
    """(T in K, sigma in S/m) on the axis of Hsu's 200 A arc, sorted by T."""
    t, s = np.array(T_AXIS) * 1e3, np.array(J_AXIS) / np.array(E_AXIS) * 1e4
    order = np.argsort(t)
    return t[order], s[order]


if __name__ == "__main__":
    t_h, s_h = hsu_sigma()
    for src, out in (("argon_lte_1atm", "argon_lte_1atm_hsusigma"), ("argon_lte_1atm_evans_tankin", "argon_lte_1atm_hsu")):
        d = dict(np.load(DATA / f"{src}.npz"))
        ratio = s_h / np.interp(t_h, d["T"], d["sigma"])
        d["sigma"] = d["sigma"] * np.interp(d["T"], t_h, ratio)
        np.savez(DATA / f"{out}.npz", **d)
        print(out, " ".join(f"{t:.0f}K:{r:.3f}" for t, r in zip(t_h, ratio)))
    d = dict(np.load(DATA / "argon_lte_1atm.npz"))
    menart = 10 ** (np.array(MENART_LOG) + 6.0)  # W m^-3 sr^-1
    ratio = np.exp(np.interp(d["T"], MENART_T, np.log(menart / np.interp(MENART_T, d["T"], d["nec"]))))
    d["nec"] = d["nec"] * ratio
    np.savez(DATA / "argon_lte_1atm_menart.npz", **d)
    print("argon_lte_1atm_menart", " ".join(f"{t:.0f}K:{r:.2f}" for t, r in zip(MENART_T[::2], np.interp(MENART_T[::2], d["T"], ratio))))
    np.savez_compressed(DATA / "argon_lte_1atm_ar2.npz", **second_ionisation(d))
    if len(sys.argv) > 1:
        np.savez_compressed(DATA / "argon_lte_1atm_ppfm.npz", **ppfm(sys.argv[1], d))
