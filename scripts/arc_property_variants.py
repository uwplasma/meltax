"""Variant gas tables for single-change runs: the conductivity implied by Hsu, Etemadi and Pfender (J. Appl. Phys. 54,
1293, 1983), and the net emission of Menart and Malik (J. Phys. D 35, 867, 2002).

The paper prints no property values (its refs. 12 and 13: Evans and Tankin radiation, Hsu and Pfender 1981 transport).
On the axis, sigma = J_x / E; J_x and E are read from Fig. 7 (p. 1296) and T from Fig. 6 (p. 1296), 200 A, 10 mm, at the
same axial distances, from 300 dpi page images (axis ticks as scale). Our sigma is multiplied by the ratio of the two,
interpolated in T and held constant outside 14.85-20.83 kK. Writes alloybot/data/argon_lte_1atm_hsusigma.npz (our
net emission, Cram) and argon_lte_1atm_hsu.npz (Evans and Tankin net emission, as Hsu used).

Menart and Malik, Fig. 2 (p. 871): pure argon, 1 atm, 0.03-2.5 um, lines and continuum, path length 0.1 cm; the
asterisk markers read at every 1 kK from a 300 dpi page image (+-0.03 decade). Our default (Cram 1985, Fig. 1(a), lines
only, 1 mm cylinder) agrees at 10 and 15 kK and is 2 to 3 times lower at 18-25 kK, where the continuum Cram leaves out
matters. Writes argon_lte_1atm_menart.npz; below 7 kK the default is scaled by the ratio at 7 kK.
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "alloybot" / "data"
X_MM = [1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9]  # mm below the tip
T_AXIS = [20.83, 19.94, 18.93, 17.59, 16.80, 16.19, 15.73, 15.49, 15.24, 14.85]  # kK, Fig. 6
J_AXIS = [2.21, 1.67, 1.39, 1.02, 0.79, 0.69, 0.57, 0.48, 0.43, 0.40]  # 1e7 A/m^2, Fig. 7
E_AXIS = [2.35, 1.82, 1.55, 1.18, 0.95, 0.84, 0.72, 0.63, 0.56, 0.50]  # 1e3 V/m, Fig. 7


MENART_T = np.arange(7, 26) * 1e3  # K
MENART_LOG = [-1.75, -0.66, 0.30, 0.99, 1.63, 2.10, 2.53, 2.82, 3.05, 3.21, 3.31, 3.38, 3.45, 3.55, 3.62, 3.73, 3.85, 3.95, 4.01]  # log10 W cm^-3 sr^-1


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
