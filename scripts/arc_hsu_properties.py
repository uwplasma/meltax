"""Gas tables with the electrical conductivity implied by Hsu, Etemadi and Pfender (J. Appl. Phys. 54, 1293, 1983).

The paper prints no property values (its refs. 12 and 13: Evans and Tankin radiation, Hsu and Pfender 1981 transport).
On the axis, sigma = J_x / E; J_x and E are read from Fig. 7 (p. 1296) and T from Fig. 6 (p. 1296), 200 A, 10 mm, at the
same axial distances, from 300 dpi page images (axis ticks as scale). Our sigma is multiplied by the ratio of the two,
interpolated in T and held constant outside 14.85-20.83 kK. Writes alloybot/data/argon_lte_1atm_hsusigma.npz (our
net emission, Cram) and argon_lte_1atm_hsu.npz (Evans and Tankin net emission, as Hsu used).
"""
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "alloybot" / "data"
X_MM = [1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9]  # mm below the tip
T_AXIS = [20.83, 19.94, 18.93, 17.59, 16.80, 16.19, 15.73, 15.49, 15.24, 14.85]  # kK, Fig. 6
J_AXIS = [2.21, 1.67, 1.39, 1.02, 0.79, 0.69, 0.57, 0.48, 0.43, 0.40]  # 1e7 A/m^2, Fig. 7
E_AXIS = [2.35, 1.82, 1.55, 1.18, 0.95, 0.84, 0.72, 0.63, 0.56, 0.50]  # 1e3 V/m, Fig. 7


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
