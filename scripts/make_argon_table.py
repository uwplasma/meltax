"""Generate the LTE argon property table used by alloybot.properties.

Thermodynamic and transport properties: Mutation++ (Scoggins et al., SoftwareX 12, 100575, 2020),
species e-, Ar, Ar+ with the RRHO thermodynamic database, run through its `mppequil` tool.
Net emission coefficient: the total radiative loss of Cram (J. Phys. D 18, 401, 1985), Fig. 1(a), computed for the
axis of an isothermal cylinder of 1 mm radius at 1 atm, read from the figure (about 0.1 in log10). Menart and Malik
(J. Phys. D 35, 867, 2002), Fig. 2, give the same within that accuracy for a 1 mm path. A second file, suffix
_evans_tankin, holds the measurement of Evans and Tankin (Phys. Fluids 10, 1137, 1967), curve A of the same figure;
Hsu, Etemadi and Pfender (1983) cite Evans and Tankin without naming the curve. Below 10 kK, where neither curve is drawn, both follow an optically
thin sum over the NIST lines of Ar I and Ar II with a non-ground lower level plus the Kramers-Unsold continuum,
scaled to join at 10 kK; that sum is also saved as nec_lines.

Usage: python make_argon_table.py MPPEQUIL NIST_ArI.tsv NIST_ArII.tsv SPECIES_XML OUT.npz [pressure_Pa]
Second ionisation is not included (Mutation++ has no Ar2+ data): use below 20 kK (results/arc/properties.md).
"""
import csv, re, subprocess, sys
import numpy as np

H, C, KB, QE, ME, EPS0 = 6.62607015e-34, 2.99792458e8, 1.380649e-23, 1.602176634e-19, 9.1093837015e-31, 8.8541878128e-12
CM = H * C * 100.0  # J per cm^-1
mppequil, f_ar1, f_ar2, f_xml, out = sys.argv[1:6]
p = float(sys.argv[6]) if len(sys.argv) > 6 else 101325.0
T = np.arange(300.0, 30000.1, 100.0)

def mpp(flags):
    cmd = [mppequil, "--species-list", "e- Ar Ar+", "--elem-x", "Ar:1.0,e-:0.0", "--thermo-db", "RRHO",
           "-T", "300:100:30000", "-P", str(p), "--no-header", "--scientific", "10", *flags]
    return np.array([[float(v) for v in ln.split()] for ln in subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.splitlines() if ln.strip()])

m = mpp(["-m", "0,3,9,11,32,33,40,4"])
assert np.allclose(m[:, 0], T)
rho, cp, h, mu, k, sigma, nd = m[:, 1:].T
# The mixture enthalpy column above lacks the ionisation (formation) energy; the equilibrium cp includes it, so h is
# rebuilt as the integral of cp, which keeps dh/dT = cp (it matches a Saha translational + ionisation estimate to 0.3 %).
h = cp[0] * T[0] + np.concatenate([[0.0], np.cumsum(0.5 * (cp[1:] + cp[:-1]) * np.diff(T))])
x_e, x_ar, x_ion = mpp(["-s", "0"]).T[-3:]

def levels(name):  # (g, E[J]) of a species from the Mutation++ species.xml
    block = re.search(r'<species name="%s">.*?</species>' % re.escape(name), open(f_xml).read(), re.S).group(0)
    return np.array([(float(g), float(e) * CM) for g, e in re.findall(r'degeneracy="\s*([\d.]+)"\s+energy="\s*([\d.]+)"', block)]).T

def lines(fn):  # upper-level energy [J], g_k, A_ki [1/s], photon energy [J], for non-resonant lines with a transition probability
    rows = []
    for r in csv.DictReader(open(fn), delimiter="\t"):
        try:
            a, ei, ek, gk = (float(r[c].strip('"[]()')) for c in ("Aki(s^-1)", "Ei(cm-1)", "Ek(cm-1)", "g_k"))
        except (ValueError, TypeError):
            continue
        if ei > 0.0:
            rows.append((ek * CM, gk, a, (ek - ei) * CM))
    return np.array(rows).T

beta = 1.0 / (KB * T)
eps = np.zeros_like(T)
for n_s, sp, fn in ((x_ar * nd, "Ar", f_ar1), (x_ion * nd, "Ar+", f_ar2)):
    g, e = levels(sp)
    q = (g[:, None] * np.exp(-e[:, None] * beta)).sum(0)
    ek, gk, a, de = lines(fn)
    eps += n_s / q * (gk[:, None] * a[:, None] * de[:, None] * np.exp(-ek[:, None] * beta)).sum(0) / (4 * np.pi)
# Kramers-Unsold continuum [W m^-3 sr^-1 Hz^-1] = C1 n_e n_i / sqrt(T), flat below the edge nu_g, exponential above it
c1 = 16 * np.pi * QE**6 / (3 * C**3 * (4 * np.pi * EPS0) ** 3 * np.sqrt(6 * np.pi * ME**3 * KB))
nu_g = (15.7596 * QE - 93144.1 * CM) / H  # ionisation energy of Ar minus the lowest 4s level
eps += c1 * (x_e * nd) * (x_ion * nd) / np.sqrt(T) * (nu_g + KB * T / H)
# log10 of the radiative loss in W/m^3 (4 pi times the net emission coefficient) against T in kK, read from Cram's Fig. 1(a)
CRAM = ((10, 8.15), (11, 8.75), (12, 9.4), (13, 9.82), (14, 10.04), (15, 10.13), (17.5, 10.17), (20, 10.25), (22.5, 10.4), (25, 10.75), (27.5, 11.1), (30, 11.35))
EVANS_TANKIN = ((10, 8.0), (11, 8.6), (12, 9.1), (13, 9.4), (14, 9.55), (15, 9.62), (17.5, 9.65), (20, 9.78), (22.5, 9.9), (25, 10.0), (30, 10.0))
for curve, name in ((CRAM, out), (EVANS_TANKIN, out.replace(".npz", "_evans_tankin.npz"))):
    tk, lg = np.array(curve).T
    nec = 10 ** np.interp(T / 1e3, tk, lg) / (4 * np.pi)
    nec = np.where(T < 1e4, eps * nec[T == 1e4] / eps[T == 1e4], nec)
    np.savez_compressed(name, T=T, rho=rho, cp=cp, h=h, mu=mu, k=k, sigma=sigma, nec=nec, nec_lines=eps, pressure=p)
for t in (5e3, 1e4, 1.5e4, 2e4, 2.5e4):
    i = int(round((t - 300) / 100))
    print(f"T={t:7.0f} rho={rho[i]:.4e} cp={cp[i]:.4e} h={h[i]:.4e} mu={mu[i]:.3e} k={k[i]:.3f} sigma={sigma[i]:.4e} nec_lines={eps[i]:.3e}")
